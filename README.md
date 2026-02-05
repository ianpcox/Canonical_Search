# Occult Research Assistant

A small AI-powered web app to help you research occult, esoteric, and related topics. The assistant is prompted to respond in a scholarly, source-aware way: distinguishing traditions, citing context, and suggesting further reading where useful.

## Features

- **Chat interface** – Ask questions about symbolism, traditions, history, primary texts, and comparative esotericism.
- **Research-oriented behavior** – The model is instructed to separate historical fact from traditional claims, symbolism, and modern speculation, and to name traditions or texts when relevant.
- **RAG (document library)** – Upload your own texts (`.txt`, `.md`, `.pdf`). The assistant retrieves relevant excerpts and grounds answers in your documents when possible, citing the source file.
- **Thematic (fuzzy) search** – Describe what you want to find in natural language (e.g. "poetry attributed to Gnostic or Cathar allegory in medieval heresy sources"). The app expands your description into multiple search phrases, retrieves candidate passages from your documents, and uses the model to extract and annotate only those that match the theme (e.g. verse read as dualist allegory, ritual imagery).
- **OpenAI-compatible API** – Works with OpenAI, Azure OpenAI, OpenRouter, or any endpoint that follows the OpenAI chat and embeddings API (including many local LLMs).

## Setup

1. **Create a virtual environment and install dependencies**

   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure your API key**

   Copy `.env.example` to `.env` and set your API key and optional base URL/model:

   ```env
   OPENAI_API_KEY=your-api-key-here
   OPENAI_BASE_URL=https://api.openai.com/v1
   OPENAI_MODEL=gpt-4o-mini
   ```

   - For **OpenAI**: use your OpenAI API key and leave `OPENAI_BASE_URL` as is (or omit it).
   - For **Azure OpenAI**: set `OPENAI_BASE_URL` to your Azure endpoint (e.g. `https://your-resource.openai.azure.com/openai/deployments/your-deployment`) and use your Azure API key.
   - For **OpenRouter** or **local LLMs**: set `OPENAI_BASE_URL` to the provider’s chat completion URL and use their API key; set `OPENAI_MODEL` to the model name they expect.

   RAG uses the same API key and base URL for embeddings. You can set `OPENAI_EMBEDDING_MODEL` (default: `text-embedding-3-small`) if your provider uses a different embedding model.

3. **Run the app**

   ```bash
   uvicorn app.main:app --reload
   ```

   Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## Usage

Type your question in the text box and press Enter or click Send. The assistant keeps conversation history for the session, so you can ask follow-ups (e.g. “Which primary sources support that?” or “Compare that to the Golden Dawn view.”).

**Thematic search:** Use the "Thematic (fuzzy) search" section to describe a research target (e.g. poetry or verse read as Gnostic/Cathar allegory, medieval heresy, dualist symbolism). The system generates several search angles, runs them over your document library, and returns only passages the model judges relevant, with short relevance notes.

**Using your documents:** In "Document library", upload `.txt`, `.md`, or `.pdf` files. They are chunked, embedded, and stored in a local vector DB (under `data/chroma`). When you chat, the app retrieves the most relevant excerpts and injects them into the prompt so the assistant can answer from your texts and cite the source filename.

## Test: canonical resources (open-source model)

A script runs the app against an OpenAI-compatible open-source model (e.g. OpenRouter or Ollama) to produce a **canonical resources** list for two themes: (1) poetry attributed to allegories for Gnostic thinking, (2) Cathar verse in medieval heresy sources. Output is written to **`output/canonical_resources_gnostic_cathar.md`** in a fixed Markdown format (title, research themes, model-generated bibliography, footer with model info).

**Run the test**

1. Install deps and configure `.env` for an open-source model (see `.env.test.example`):
   - **OpenRouter:** `OPENAI_BASE_URL=https://openrouter.ai/api/v1`, `OPENAI_MODEL=meta-llama/llama-3.1-70b-instruct`, and your `OPENAI_API_KEY`.
   - **Ollama (local):** `OPENAI_BASE_URL=http://localhost:11434/v1`, `OPENAI_API_KEY=ollama`, `OPENAI_MODEL=llama3.1` (run `ollama run llama3.1` first).
2. Either start the app in one terminal (`uvicorn app.main:app --host 127.0.0.1 --port 8000`) and in another run:
   ```bash
   python scripts/test_canonical_resources.py
   ```
   Or have the script start the app: set `TEST_START_SERVER=1` and run `python scripts/test_canonical_resources.py`.
3. Open `output/canonical_resources_gnostic_cathar.md` for the generated bibliography.

A sample/placeholder version of the output file is in `output/` to illustrate the Markdown format; the script overwrites it when run successfully.

## Project layout

- `app/main.py` – FastAPI app, `/api/chat`, `/api/documents`, and `/api/search` (thematic fuzzy search), research system prompt, RAG context injection.
- `app/rag.py` – Document loading (PDF, TXT, MD), chunking, OpenAI embeddings, Chroma vector store.
- `app/static/index.html` – Single-page chat UI and document upload.
- `data/chroma/` – Persisted vector store (created on first upload; ignored by git).
- `.env` – Your API key and optional settings (not committed; copy from `.env.example`).
- `scripts/test_canonical_resources.py` – Test script for canonical resources list via chat API; writes `output/canonical_resources_gnostic_cathar.md`.
- `output/` – Generated report (ignored by git); see "Test: canonical resources" above.

## Optional next steps

- **Sessions** – Persist conversations (e.g. in SQLite or JSON) so you can resume research later.
- **Export** – Add “Copy” or “Export to Markdown” for answers and threads.
- **Delete documents** – Add an endpoint and UI to remove a document from the library.
