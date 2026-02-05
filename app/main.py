import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from openai import OpenAI

from app import rag

load_dotenv()

app = FastAPI(title="Occult Research Assistant")

RESEARCH_SYSTEM_PROMPT = """You are a scholarly research assistant specializing in occult, esoteric, and related traditions. Your role is to help the user explore these topics in a clear, organized, and academically informed way.

Guidelines:
- Be precise and cite traditions, texts, or historical context when relevant (e.g., "In the Hermetic tradition...", "According to the Key of Solomon...", "Historically, in 19th-century occultism...").
- Distinguish between: established historical facts, traditional claims, symbolic or allegorical interpretations, and modern reconstructions or speculation.
- When a claim is debated or varies by tradition, say so briefly.
- Suggest further reading or primary sources when appropriate.
- Keep responses structured (short paragraphs, bullet points where useful) and suitable for research notes.
- Remain neutral and descriptive; do not advocate for or against any belief system."""

SEARCH_QUERY_EXPANSION_PROMPT = """You are helping search through historical and religious source material (e.g. medieval heresy, Cathars, Gnostics, esoteric traditions). The user has described a thematic search in natural language. Your task is to generate 5 to 7 short search phrases that will find relevant passages in a document collection.

Guidelines:
- Include the user's exact topics and synonyms (e.g. Cathar, Cathars, medieval dualism; Gnostic, Gnosticism, gnosis).
- Include related concepts (e.g. poetry, verse, hymn; allegory, symbolism, dualist imagery; heresy, inquisition, persecution).
- Include specific terms scholars use (e.g. "perfecti", "consolamentum", "Bogomil", "Manichaean", "aeon", "pleroma").
- Each phrase should be 2 to 8 words; mix broad and specific. Output ONLY the phrases, one per line, no numbering or bullets."""

SEARCH_ANNOTATE_PROMPT = """You are analyzing excerpts from historical/religious source material. The user is looking for passages that match a thematic description (e.g. poetry attributed to Gnostic or Cathar allegory, medieval heresy sources). For each excerpt below, decide if it is relevant to the theme. If relevant, write a very short note (one line) explaining why: e.g. "poetry with dualist imagery", "verse read as Gnostic allegory", "Cathar ritual reference". If not relevant, output "NOT_RELEVANT" for that excerpt. Keep the user's research goal in mind: they want to find and extract material that fits the theme.

Output format: for each excerpt, on a new line, write either "NOT_RELEVANT" or a single-line relevance note. Use exactly the same number of lines as excerpts (one line per excerpt). No other text."""


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]


class ChatResponse(BaseModel):
    content: str
    role: str = "assistant"


class SearchRequest(BaseModel):
    query: str


class SearchPassage(BaseModel):
    source: str
    text: str
    relevance_note: str | None = None


class SearchResponse(BaseModel):
    search_phrases: list[str]
    passages: list[SearchPassage]
    summary: str | None = None


def get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your-api-key-here":
        raise HTTPException(
            status_code=503,
            detail="OPENAI_API_KEY is not set. Copy .env.example to .env and add your API key.",
        )
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    return OpenAI(api_key=api_key, base_url=base_url)


def _build_system_prompt(rag_context: str | None) -> str:
    base = RESEARCH_SYSTEM_PROMPT
    if not rag_context or not rag_context.strip():
        return base
    return base + """

The following excerpts are from the user's uploaded documents. Use them to ground your answers when relevant; cite the source filename (e.g. "In your document X..."). If the excerpts do not bear on the question, rely on your general knowledge and say so if appropriate.

--- Excerpts from your documents ---
""" + rag_context.strip() + "\n--- End excerpts ---"


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    client = get_client()
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # RAG: retrieve relevant chunks using the last user message
    last_user = next((m.content for m in reversed(request.messages) if m.role == "user"), None)
    rag_context = None
    if last_user:
        chunks = rag.query_documents(last_user, n_results=5)
        if chunks:
            rag_context = "\n\n".join(
                f"[Source: {c['source']}]\n{c['text']}" for c in chunks
            )

    system_content = _build_system_prompt(rag_context)
    openai_messages = [{"role": "system", "content": system_content}]
    for m in request.messages:
        openai_messages.append({"role": m.role, "content": m.content})

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=openai_messages,
        )
        choice = resp.choices[0]
        return ChatResponse(content=choice.message.content or "", role="assistant")
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


ALLOWED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf"}


@app.post("/api/documents")
def upload_document(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Allowed types: {', '.join(ALLOWED_EXTENSIONS)}. Got: {ext or 'no extension'}.",
        )
    content = file.file.read()
    try:
        n, err = rag.add_document(file.filename or "unnamed", content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    if err:
        raise HTTPException(status_code=400, detail=err)
    return {"filename": file.filename, "chunks_added": n}


@app.get("/api/documents")
def list_documents():
    return {"documents": rag.list_documents()}


def _expand_search_query(client: OpenAI, user_query: str, model: str) -> list[str]:
    """Use LLM to generate 5-7 search phrases from the user's thematic description."""
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SEARCH_QUERY_EXPANSION_PROMPT},
            {"role": "user", "content": user_query.strip()},
        ],
    )
    raw = (resp.choices[0].message.content or "").strip()
    phrases = [line.strip() for line in raw.splitlines() if line.strip()][:7]
    if not phrases:
        phrases = [user_query.strip()]
    return phrases


def _annotate_passages(
    client: OpenAI,
    user_query: str,
    passages: list[dict],
    model: str,
) -> list[str]:
    """Return one relevance note per passage (or NOT_RELEVANT)."""
    if not passages:
        return []
    numbered = "\n\n".join(
        f"[{i+1}]\nSource: {p['source']}\n{p['text']}" for i, p in enumerate(passages)
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SEARCH_ANNOTATE_PROMPT},
            {"role": "user", "content": f"User's theme: {user_query}\n\nExcerpts:\n\n{numbered}"},
        ],
    )
    raw = (resp.choices[0].message.content or "").strip()
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    # Match by count: if we have N passages, take first N lines
    return lines[: len(passages)]


@app.post("/api/search", response_model=SearchResponse)
def thematic_search(request: SearchRequest):
    if not request.query or not request.query.strip():
        return SearchResponse(search_phrases=[], passages=[], summary=None)
    client = get_client()
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # 1. Expand query into multiple search phrases (fuzzy)
    try:
        search_phrases = _expand_search_query(client, request.query, model)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Query expansion failed: {e}")

    # 2. Multi-query retrieval over document library
    passages = rag.query_documents_multi(
        search_phrases,
        n_per_query=4,
        max_total=25,
    )
    if not passages:
        return SearchResponse(
            search_phrases=search_phrases,
            passages=[],
            summary="No matching passages in your document library. Upload relevant sources (e.g. on medieval heresy, Cathars, Gnostics) and try again.",
        )

    # 3. Annotate: which passages match the theme and why
    try:
        notes = _annotate_passages(client, request.query, passages, model)
    except Exception as e:
        notes = [None] * len(passages)
    while len(notes) < len(passages):
        notes.append(None)

    # 4. Keep only passages the annotator marked relevant
    out_passages: list[SearchPassage] = []
    for p, note in zip(passages, notes):
        if note and note.upper() != "NOT_RELEVANT":
            out_passages.append(
                SearchPassage(source=p["source"], text=p["text"], relevance_note=note)
            )

    summary = (
        f"Found {len(out_passages)} passage(s) matching the theme (from {len(passages)} retrieved)."
        if out_passages
        else f"No passages clearly matched the theme among {len(passages)} retrieved. Try broadening your description or adding more source material."
    )
    return SearchResponse(search_phrases=search_phrases, passages=out_passages, summary=summary)


# Serve frontend
static_dir = Path(__file__).resolve().parent / "static"
if static_dir.is_dir():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/")
    def index():
        return FileResponse(static_dir / "index.html")

