"""
HR Policy RAG chatbot (Ollama + ChromaDB + FastAPI)

Usage:
    python app.py ingest   -> run once (and again whenever chunk settings or the md file change)
    python app.py          -> starts the app at http://127.0.0.1:8000

Install:
    pip install ollama chromadb fastapi uvicorn
"""
import math
import os
import random
import re
from typing import Optional
import sys
import time
from collections import Counter

import chromadb
import ollama
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

# ---------------- CONFIG ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MD_FILE = r"D:/Python Notes Full/RAG -Projects/Model_R&D_Chatbot/local_ollama_model2/jsrs.md"  # <-- your md file path
UI_FILE = os.path.join(BASE_DIR, "chatbot_ui.html")  # keep chatbot_ui.html next to app.py
DB_DIR = os.path.join(BASE_DIR, "chroma_db")
COLLECTION = "hr_policy"

EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.1:8b"  # For 3x faster replies on CPU/6GB GPU: "llama3.2:3b" (run: ollama pull llama3.2:3b)

CHUNK_SIZE = 1500       # characters per chunk
CHUNK_OVERLAP =0     # safety overlap so split paragraphs never lose boundary sentences
TOP_K = 5               # focused chunks = much faster LLM prefill
MAX_CONTEXT_CHARS = 5500  # fits comfortably in VRAM + fast prompt eval while keeping full sections
NUM_CTX = 4096          # prevents KV-cache VRAM overflow (CPU spill causes 5x-10x slowdown)
TEMPERATURE = 0.1       # low = fewer hallucinations
NUM_PREDICT = 800       # fast complete answers without slow runaway generation
MAX_PER_SECTION = 3     # max chunks from the same heading
MIN_SIM = 0.40          # drop weak dense-only matches
RRF_K = 60              # Reciprocal Rank Fusion constant
BATCH = 32              # chunks embedded per request
# ----------------------------------------

client = chromadb.PersistentClient(path=DB_DIR)
_BM25_CACHE = {"count": -1, "index": None}
_ANSWER_CACHE = {}  # fast in-memory cache: normalized question -> response dict

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "do", "does",
    "explain", "for", "from", "give", "how", "i", "in", "is", "it", "list", "me",
    "meaning", "my", "of", "on", "or", "please", "show", "tell", "that", "the",
    "their", "this", "to", "us", "was", "we", "what", "when", "where", "which",
    "who", "why", "with", "would", "you", "your",
}


def get_collection():
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


# ================= FRIENDLY CONVERSATION =================
GREET = r"(?:hi+|hello+|hey+|hiya|howdy|namaste|vanakkam|greetings|good\s+(?:morning|afternoon|evening))"
FILLER = r"(?:there|team|bot|buddy|assistant|everyone|all|sir|madam|mam)"
QUESTION_WORDS = r"\b(?:what|who|how|when|where|why|which|explain|define|tell|show|list|give)\b"

GREETING_REPLIES = [
    "Hello! 👋 Welcome! I'm your Policy Assistant. How can I help you today?",
    "Hi there! 😊 Great to see you. Ask me anything about the policy document and I'll do my best to help.",
    "Hey! 👋 I'm here to help you with the policy document. What would you like to know?",
]
HOW_ARE_YOU_REPLIES = [
    "I'm doing great, thank you for asking! 😊 How can I help you today?",
    "All good here! 😊 What would you like to know about the policy today?",
]
THANKS_REPLIES = [
    "You're most welcome! 😊 Let me know if you need anything else.",
    "Happy to help! 🙌 Feel free to ask if you have more questions.",
    "Glad I could help! 😊 I'm here whenever you need me.",
]
BYE_REPLIES = [
    "Goodbye! 👋 Have a wonderful day. Come back anytime you have a question!",
    "Take care! 😊 It was nice chatting with you. See you next time!",
    "Bye for now! 👋 I'm always here if you need help with the policy.",
]
ACK_REPLIES = [
    "Great! 😊 Is there anything else you'd like to know?",
    "Glad to hear that! 🙌 Feel free to ask me anything else about the policy.",
]
ABOUT_REPLIES = [
    "I'm your Policy Assistant 🤖. I answer questions using only the policy document, "
    "such as definitions, processes, steps, and dashboard details. "
    "Just type your question, for example: \"What is JSRS?\"",
]
EMPTY_REPLIES = [
    "It looks like your message was empty 😊. Please type your question and I'll be happy to help!",
]
NOT_FOUND_REPLIES = [
    "I'm sorry 😔, I couldn't find that in the policy document. "
    "Could you try rephrasing your question or using different keywords?",
    "Hmm, I couldn't find this in the policy document 🤔. "
    "Try asking in a different way, or check the exact term and I'll look again!",
]
INTRO_LINES = [
    "Sure! Here's what I found 😊",
    "Happy to help! Here are the details 👇",
    "Great question! Here's the complete answer 👇",
    "Here's what the policy says 👇",
]
OUTRO_LINES = [
    "I hope this helps! 😊 Feel free to ask me anything else.",
    "Let me know if you'd like more details on any part! 🙌",
    "Anything else I can help you with? 😊",
]


def _clean(q):
    q = re.sub(r"[^a-z0-9\s']", " ", q.lower())
    return re.sub(r"\s+", " ", q).strip()


def small_talk(question):
    """Returns a friendly reply for greetings / thanks / bye / etc., else None."""
    q = _clean(question)
    if not q:
        return random.choice(EMPTY_REPLIES)
    words = q.split()
    has_question = re.search(QUESTION_WORDS, q) is not None

    if len(words) <= 7 and re.search(
        r"\b(?:bye+|good\s*bye|see\s+you|see\s+ya|good\s+night|take\s+care|cya|talk\s+later|"
        r"that'?s\s+all|nothing\s+else|no\s+more\s+questions)\b", q):
        return random.choice(BYE_REPLIES)

    if len(words) <= 6 and not has_question and re.search(
        r"\b(?:thanks|thank\s+you|thank\s+u|thx|tq|ty|many\s+thanks)\b", q):
        return random.choice(THANKS_REPLIES)

    if re.fullmatch(rf"{GREET}(?:\s+{FILLER})?(?:\s+how\s+are\s+(?:you|u)(?:\s+doing)?)?(?:\s+today)?", q):
        return random.choice(GREETING_REPLIES)

    if re.fullmatch(r"(?:how\s+are\s+(?:you|u)(?:\s+doing)?(?:\s+today)?|how'?s\s+it\s+going|how\s+is\s+it\s+going|"
                    r"what'?s\s+up|wassup)", q):
        return random.choice(HOW_ARE_YOU_REPLIES)

    if re.fullmatch(r"(?:who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do|what\s+do\s+you\s+do|"
                    r"what'?s\s+your\s+name|what\s+is\s+your\s+name|your\s+name|help|help\s+me|can\s+you\s+help(?:\s+me)?)", q):
        return random.choice(ABOUT_REPLIES)

    if re.fullmatch(r"(?:ok+(?:ay)?|okk|k|fine|cool|great|nice|good|awesome|alright|got\s+it|understood|perfect|sure)"
                    r"(?:\s+(?:thanks|thank\s+you))?", q):
        return random.choice(ACK_REPLIES)

    return None


def split_greeting(question):
    """'hi, what is JSRS?' -> ('Hello! 👋 ', 'what is JSRS?'). No greeting -> ('', question)."""
    m = re.match(rf"(?is)^\s*{GREET}(?:\s+{FILLER})?\s*[,!.:\-]*\s+(.+)$", question)
    if m:
        return "Hello! 👋 ", m.group(1).strip()
    return "", question


# ---------- chunking (no langchain needed) ----------
def split_text(text, size, overlap):
    """Paragraph-aware splitter with optional overlap."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        pieces = [p] if len(p) <= size else re.split(r"(?<=[.!?\n])\s+", p)
        for piece in pieces:
            if len(cur) + len(piece) + 2 <= size:
                cur = f"{cur}\n\n{piece}" if cur else piece
            else:
                if cur:
                    chunks.append(cur)
                tail = cur[-overlap:] if (cur and overlap > 0) else ""
                cur = f"{tail}\n\n{piece}" if tail else piece
    if cur:
        chunks.append(cur)
    return chunks


def load_chunks(path):
    """Splits markdown by H1-H4 while preserving Parent > Subtopic hierarchy."""
    with open(path, encoding="utf-8") as f:
        text = f.read()

    parts = re.split(r"(?m)^(?=#{1,4}\s)", text)
    chunks = []
    stack = {}  # level -> heading text

    for part in parts:
        part = part.strip()
        if not part:
            continue
        first_line = part.splitlines()[0]
        m = re.match(r"^(#{1,4})\s+(.+)$", first_line)
        if m:
            lvl = len(m.group(1))
            title = m.group(2).strip()
            stack[lvl] = title
            for k in list(stack.keys()):
                if k > lvl:
                    del stack[k]
            heading = " > ".join(stack[k] for k in sorted(stack))
        else:
            heading = ""

        for c in split_text(part, CHUNK_SIZE, CHUNK_OVERLAP):
            if heading:
                c = f"[{heading}]\n{c}"
            chunks.append(c)
    return chunks


# ---------- ingest ----------
def ingest():
    chunks = load_chunks(MD_FILE)
    print(f"Total chunks: {len(chunks)}")

    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = get_collection()

    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i + BATCH]
        embs = ollama.embed(
            model=EMBED_MODEL,
            input=["search_document: " + c for c in batch],
            keep_alive="30m",
        )["embeddings"]
        col.add(
            ids=[f"c{i + j}" for j in range(len(batch))],
            documents=batch,
            embeddings=embs,
        )
        print(f"Embedded {min(i + BATCH, len(chunks))}/{len(chunks)}")

    _BM25_CACHE["count"] = -1
    _ANSWER_CACHE.clear()
    print("Ingest done.")


# ---------- keyword search (BM25) + heading-aware reranking ----------
def _tokenize(text):
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


class BM25Index:
    """Pure-Python BM25 keyword index over existing ChromaDB chunks."""

    def __init__(self, ids, docs):
        self.ids = ids
        self.docs = docs
        self.n = len(docs)
        self.df = Counter()
        self.tfs = []
        self.lens = []
        for d in docs:
            toks = _tokenize(d)
            tf = Counter(toks)
            self.tfs.append(tf)
            self.lens.append(len(toks))
            for t in tf:
                self.df[t] += 1
        self.avg_dl = (sum(self.lens) / self.n) if self.n else 1.0

    def search(self, query, top_k=20):
        q_toks = _tokenize(query)
        if not q_toks or self.n == 0:
            return []
        k1, b = 1.5, 0.75
        out = []
        for i in range(self.n):
            tf = self.tfs[i]
            dl = self.lens[i]
            score = 0.0
            for t in q_toks:
                f = tf.get(t, 0)
                if f == 0:
                    continue
                df = self.df[t]
                idf = math.log((self.n - df + 0.5) / (df + 0.5) + 1.0)
                score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * (dl / self.avg_dl)))
            if score > 0:
                out.append((self.ids[i], self.docs[i], score))
        out.sort(key=lambda x: -x[2])
        return out[:top_k]


def get_bm25(col):
    cnt = col.count()
    if _BM25_CACHE["index"] is not None and _BM25_CACHE["count"] == cnt:
        return _BM25_CACHE["index"]
    all_docs = col.get(include=["documents"])
    idx = BM25Index(all_docs["ids"], all_docs["documents"])
    _BM25_CACHE["count"] = cnt
    _BM25_CACHE["index"] = idx
    return idx


def heading_of(d):
    first = d.splitlines()[0].strip()
    if first.startswith("["):
        return first.strip("[]")
    return first.lstrip("# ").strip()


def chunk_num(cid):
    m = re.search(r"(\d+)$", str(cid))
    return int(m.group(1)) if m else 0


def heading_boost(heading, question):
    """Gives a strong boost when the section heading directly matches the user's question intent."""
    if not heading:
        return 0.0
    h_low = heading.lower()
    leaf = h_low.split(">")[-1].strip()
    q_toks = set(_tokenize(question))
    if not q_toks:
        return 0.0

    leaf_toks = set(_tokenize(leaf))

    def matches(qt, ht_set):
        return qt in ht_set or f"{qt}s" in ht_set or qt.rstrip("s") in ht_set

    hits = sum(1 for qt in q_toks if matches(qt, leaf_toks))
    boost = 0.02 * hits

    is_def_q = bool(re.search(r"\b(?:what\s+(?:is|are|does)|who\s+is|define|meaning\s+of|full\s+form|explain)\b", question, re.I))
    if is_def_q and hits > 0:
        if re.search(r"\b(?:what\s+(?:a|an|the|is|are|it\s+is)|overview|introduction|about)\b", leaf):
            boost += 0.05
    return boost


def definition_chunks(bm25, question):
    """In-memory definition lookup (<1ms) for 'what is BGI' or 'what is JSRS and CMS'."""
    matches = re.findall(
        r"(?:what\s+(?:is|are|does)|who\s+is|define|meaning\s+of|full\s+form\s+of|explain)\s+(?:the\s+)?([A-Za-z][A-Za-z0-9\-]{1,12})\b",
        question,
        flags=re.I,
    )
    acronyms = re.findall(r"\b[A-Z][A-Z0-9\-]{1,9}\b", question)
    terms = list(dict.fromkeys([t.upper() for t in matches] + acronyms))
    if not terms:
        return []

    found = {}
    for term in terms[:3]:
        pats = (f"What is {term}", f"What are {term}", f"{term} (", f"**{term}**", f"{term} is ", f"{term} stands")
        hits = 0
        for cid, d in zip(bm25.ids, bm25.docs):
            if any(p in d for p in pats):
                found[cid] = d
                hits += 1
                if hits >= 3:
                    break
    return list(found.items())


def retrieve(col, question, top_k):
    """Fast hybrid retrieval with batched embeddings, child-subtopic expansion, and full-section completion."""
    split_re = r"\band\b(?=\s+(?:what|who|how|when|where|why|which)\b)|\?|;"
    parts = [p.strip() for p in re.split(split_re, question, flags=re.I) if len(p.strip()) > 8]
    queries = [question] + (parts if len(parts) > 1 else [])

    bm25 = get_bm25(col)
    n_res = max(1, min(top_k * 2, col.count()))

    doc_map = {}
    dense_sim = {}
    kw_hit = set()
    rrf = Counter()

    # Batch all query embeddings in one HTTP call and keep model warm
    q_embs = ollama.embed(
        model=EMBED_MODEL,
        input=["search_query: " + q for q in queries],
        keep_alive="30m",
    )["embeddings"]

    for qtext, emb in zip(queries, q_embs):
        res = col.query(
            query_embeddings=[emb],
            n_results=n_res,
            include=["documents", "distances"],
        )
        for rank, (cid, d, dist) in enumerate(
            zip(res["ids"][0], res["documents"][0], res["distances"][0]), start=1
        ):
            sim = max(0.0, 1.0 - dist)
            doc_map[cid] = d
            if cid not in dense_sim or sim > dense_sim[cid]:
                dense_sim[cid] = sim
            rrf[cid] += 1.0 / (RRF_K + rank)

        for rank, (cid, d, _) in enumerate(bm25.search(qtext, top_k=n_res), start=1):
            doc_map[cid] = d
            kw_hit.add(cid)
            rrf[cid] += 1.0 / (RRF_K + rank)

    for cid, d in definition_chunks(bm25, question):
        doc_map[cid] = d
        dense_sim[cid] = max(dense_sim.get(cid, 0.0), 0.99)
        kw_hit.add(cid)
        rrf[cid] += 0.10

    for cid in list(rrf.keys()):
        rrf[cid] += heading_boost(heading_of(doc_map[cid]), question)

    ranked = rrf.most_common()
    if not ranked:
        return []

    picked = []
    seen = set()
    per_heading = Counter()
    total_chars = 0

    def add_section_siblings(target_heading, base_score, include_children=False):
        nonlocal total_chars
        if not target_heading:
            return
        if include_children:
            siblings = [
                (cid, d) for cid, d in zip(bm25.ids, bm25.docs)
                if heading_of(d) == target_heading or heading_of(d).startswith(target_heading + " > ")
            ]
        else:
            siblings = [
                (cid, d) for cid, d in zip(bm25.ids, bm25.docs)
                if heading_of(d) == target_heading
            ]
        siblings.sort(key=lambda x: chunk_num(x[0]))
        for cid, d in siblings:
            if cid in seen:
                continue
            h = heading_of(d)
            if per_heading[h] >= MAX_PER_SECTION:
                continue
            if total_chars + len(d) > MAX_CONTEXT_CHARS and picked:
                break
            picked.append((cid, d, dense_sim.get(cid, 0.80), cid in kw_hit, base_score))
            seen.add(cid)
            per_heading[h] += 1
            total_chars += len(d)

    # Complete #1 best section + all its child subtopics
    top_cid, top_score = ranked[0]
    add_section_siblings(heading_of(doc_map[top_cid]), top_score, include_children=True)

    # Complete sibling chunks for remaining top matching sections so no paragraph is half-missing
    for cid, score in ranked:
        if len(picked) >= top_k or total_chars >= MAX_CONTEXT_CHARS:
            break
        if cid in seen:
            continue
        sim = dense_sim.get(cid, 0.0)
        if len(picked) >= 3 and sim < MIN_SIM and cid not in kw_hit:
            continue
        add_section_siblings(heading_of(doc_map[cid]), score, include_children=False)

    sec_best = {}
    for _, d, _, _, score in picked:
        h = heading_of(d)
        if h not in sec_best or score > sec_best[h]:
            sec_best[h] = score

    picked.sort(key=lambda x: (-sec_best[heading_of(x[1])], chunk_num(x[0])))
    return [(d, sim, is_kw) for _, d, sim, is_kw, _ in picked]


# ---------- prompts ----------
SYSTEM_PROMPT = """You are a warm, helpful, user-friendly policy assistant. Give a COMPLETE, CLEAR, and EASY-TO-UNDERSTAND answer organized with **Subtopics** using ONLY the provided Context.

Rules:
1. Include EVERY point, detail, condition, example, number, link, and step from the Context that answers the question — NEVER summarize, shorten, or skip any sentence or subtopic.
2. If a paragraph contains multiple details, include ALL of them completely rather than condensing them into one short line.
3. If the answer appears in more than one section or subtopic of the Context, include EVERY matching subtopic under its own bold heading.
4. Use ONLY facts from the Context. Never add outside knowledge or guess acronyms.
5. If the answer is truly not in the Context, reply ONLY with:
   I could not find this in the policy document.
6. Never write robotic meta-references like "is explained in [2.8 ...]" or "according to the context".
7. Do not add greetings or closing lines (those are added automatically).

Subtopic & Formatting rules (ALWAYS follow this structure):
- Start with 1 short, plain-English overview sentence answering the question directly.
- Then group ALL details under clear **Bold Subtopic** headings taken from the Context (e.g., **What a Tender Notice Is**, **Key Features**, **How Suppliers Read It**, **Dashboard Boxes**).
- Under each bold subtopic, write clean "- " bullet points or complete sentences covering every detail completely:
  - For items/boxes/links: "- **Item Name** — clear, complete explanation"
  - For workflows/processes: "- **Step 1:** ...", "- **Step 2:** ..." in exact order."""


# ---------- answer ----------
def answer(question, top_k=TOP_K):
    t0 = time.time()

    # 1) greetings / thanks / bye / small talk -> instant reply
    reply = small_talk(question)
    if reply:
        return {"answer": reply, "sources": []}

    # 2) "hi, what is JSRS?" -> greet, then answer the real question
    greeting, clean_q = split_greeting(question)
    follow_reply = small_talk(clean_q)
    if follow_reply:
        return {"answer": greeting + follow_reply, "sources": []}

    col = get_collection()
    if col.count() == 0:
        return {
            "answer": "The document is not indexed yet 😊. Please run: python app.py ingest",
            "sources": [],
        }

    # 3) Instant cache hit for repeated questions
    cache_key = (_clean(clean_q), top_k)
    if cache_key in _ANSWER_CACHE:
        cached = _ANSWER_CACHE[cache_key]
        final = f"{greeting}{random.choice(INTRO_LINES)}\n\n{cached['body']}\n\n{random.choice(OUTRO_LINES)}"
        print(f"[debug] question : {clean_q} | CACHE HIT ({time.time() - t0:.2f}s)")
        return {"answer": final, "sources": cached["sources"]}

    picked = retrieve(col, clean_q, top_k)
    t_ret = time.time() - t0
    docs = [d for d, _, _ in picked]
    context = "\n\n---\n\n".join(docs)

    sections = list(dict.fromkeys(heading_of(d) for d in docs))
    print(f"[debug] question : {clean_q}")
    print(f"[debug] sections : {sections}")
    print(f"[debug] chunks   : {len(docs)} | chars: {len(context)} | retrieve: {t_ret:.2f}s")

    user_prompt = f"""Context:
{context}

Question: {clean_q}"""

    t1 = time.time()
    out = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        options={"num_ctx": NUM_CTX, "temperature": TEMPERATURE, "num_predict": NUM_PREDICT},
        keep_alive="30m",
    )
    text = out["message"]["content"].strip()
    print(f"[debug] llm time : {time.time() - t1:.2f}s | total: {time.time() - t0:.2f}s")

    if "could not find this in the policy document" in text.lower() and len(text) < 150:
        return {"answer": greeting + random.choice(NOT_FOUND_REPLIES), "sources": []}

    sources = []
    for i, (d, sim, is_kw) in enumerate(picked, start=1):
        h = heading_of(d)
        label = f"Policy {i}: {h}" if h else f"Policy {i}"
        score = f"{round(sim * 100)}%" if sim > 0 else "keyword match"
        if is_kw and sim > 0:
            score += " + keyword"
        sources.append({"heading": f"{label} ({score})", "text": d})

    _ANSWER_CACHE[cache_key] = {"body": text, "sources": sources}
    final = f"{greeting}{random.choice(INTRO_LINES)}\n\n{text}\n\n{random.choice(OUTRO_LINES)}"
    return {"answer": final, "sources": sources}


# ---------- API ----------
api = FastAPI(title="Policy Assistant")
api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: Optional[str] = None
    message: Optional[str] = None
    query: Optional[str] = None
    top_k: int = TOP_K
    session_id: Optional[str] = None
    user_id: Optional[str] = None


@api.post("/chat")
def chat(req: ChatRequest):
    q = req.question or req.message or req.query or ""
    try:
        result = answer(q, req.top_k)
        result["response"] = result["answer"]  # UI "response" expect pannaalum work aagum
        return result
    except Exception as e:
        msg = ("Oops, something went wrong on my side 😔. Please make sure Ollama is running and try again.\n\n"
               f"(Details: {e})")
        return {"answer": msg, "response": msg, "sources": []}


@api.get("/health")
def health():
    return {"status": "ok", "chunks": get_collection().count()}


@api.get("/sessions/{user_id}")
def get_sessions(user_id: str):
    return {"user_id": user_id, "sessions": []}


@api.get("/")
def home():
    if os.path.exists(UI_FILE):
        return FileResponse(UI_FILE)
    return HTMLResponse("API is running. Put chatbot_ui.html next to app.py to see the UI here.")


# ---------- main ----------
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "ingest":
        ingest()
    else:
        import uvicorn

        print("Warming up models...")
        try:
            ollama.embed(model=EMBED_MODEL, input="warmup", keep_alive="30m")
            ollama.chat(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": "hi"}],
                options={"num_predict": 1},
                keep_alive="30m",
            )
        except Exception as e:
            print(f"Warmup skipped: {e}")

        print("Open http://127.0.0.1:8000 in your browser")
        uvicorn.run(api, host="127.0.0.1", port=8000)