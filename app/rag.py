import os
import uuid
from pathlib import Path

from pypdf import PdfReader
import chromadb
from openai import OpenAI

CHUNK_SIZE = 700
CHUNK_OVERLAP = 120
COLLECTION_NAME = "occult_research"
CHROMA_PATH = Path(__file__).resolve().parent.parent / "data" / "chroma"


def _get_embed_client() -> OpenAI | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your-api-key-here":
        return None
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    return OpenAI(api_key=api_key, base_url=base_url)


def _get_collection():
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _load_pdf(content: bytes) -> str:
    from io import BytesIO
    reader = PdfReader(BytesIO(content))
    parts = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            parts.append(text)
    return "\n\n".join(parts)


def load_text_from_file(content: bytes, filename: str) -> str:
    ext = (Path(filename).suffix or "").lower()
    if ext == ".pdf":
        return _load_pdf(content)
    if ext in (".txt", ".md", ".markdown"):
        return content.decode("utf-8", errors="replace")
    return content.decode("utf-8", errors="replace")


def chunk_text(text: str) -> list[str]:
    chunks = []
    start = 0
    text = text.strip()
    if not text:
        return chunks
    while start < len(text):
        end = start + CHUNK_SIZE
        if end < len(text):
            # try to break at a word or newline
            break_at = text.rfind(" ", start, end + 1)
            if break_at == -1:
                break_at = text.rfind("\n", start, end + 1)
            if break_at != -1 and break_at > start:
                end = break_at + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - CHUNK_OVERLAP if end < len(text) else len(text)
    return chunks


def _embed_batch(client: OpenAI, texts: list[str], model: str) -> list[list[float]]:
    if not texts:
        return []
    resp = client.embeddings.create(input=texts, model=model)
    return [item.embedding for item in resp.data]


def add_document(filename: str, content: bytes) -> tuple[int, str]:
    """Ingest a document into the vector store. Returns (chunk_count, error_message)."""
    client = _get_embed_client()
    if not client:
        return 0, "OPENAI_API_KEY not set; cannot embed documents."
    try:
        text = load_text_from_file(content, filename)
    except Exception as e:
        return 0, f"Failed to read file: {e}"
    if not text.strip():
        return 0, "File is empty or no text could be extracted."
    chunks = chunk_text(text)
    if not chunks:
        return 0, "No text chunks produced."
    model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    embeddings = _embed_batch(client, chunks, model)
    if len(embeddings) != len(chunks):
        return 0, "Embedding count mismatch."
    coll = _get_collection()
    ids = [str(uuid.uuid4()) for _ in chunks]
    metadatas = [{"source": filename} for _ in chunks]
    coll.add(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
    return len(chunks), ""


def query_documents(query: str, n_results: int = 5) -> list[dict]:
    """Return relevant chunks from the document store. Each dict has 'text' and 'source'."""
    client = _get_embed_client()
    if not client:
        return []
    coll = _get_collection()
    if coll.count() == 0:
        return []
    model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    q_emb = client.embeddings.create(input=[query], model=model)
    query_embedding = q_emb.data[0].embedding
    result = coll.query(query_embeddings=[query_embedding], n_results=min(n_results, coll.count()))
    out = []
    if result["documents"] and result["documents"][0]:
        for doc, meta in zip(result["documents"][0], result["metadatas"][0] or []):
            out.append({"text": doc, "source": (meta or {}).get("source", "?")})
    return out


def query_documents_multi(
    queries: list[str],
    n_per_query: int = 4,
    max_total: int = 25,
) -> list[dict]:
    """Run multiple queries and merge results, deduplicating by (source, text). Returns up to max_total chunks."""
    seen: set[tuple[str, str]] = set()
    out: list[dict] = []
    for q in queries:
        if not q or not q.strip():
            continue
        chunks = query_documents(q.strip(), n_results=n_per_query)
        for c in chunks:
            key = (c["source"], c["text"])
            if key not in seen:
                seen.add(key)
                out.append(c)
                if len(out) >= max_total:
                    return out
    return out


def list_documents() -> list[dict]:
    """List unique source filenames and total chunk count."""
    coll = _get_collection()
    n = coll.count()
    if n == 0:
        return []
    # Chroma doesn't have a direct "list unique metadatas"; get all and aggregate
    result = coll.get(include=["metadatas"])
    sources: dict[str, int] = {}
    for meta in (result.get("metadatas") or []):
        src = (meta or {}).get("source", "?")
        sources[src] = sources.get(src, 0) + 1
    return [{"name": k, "chunks": v} for k, v in sorted(sources.items())]
