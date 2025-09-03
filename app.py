# StudyMate: An AI‑Powered PDF Q\&A System (Python + Streamlit + FAISS + Watsonx)

> Drop these files into a new folder in VS Code and run with `python -m venv .venv && source .venv/bin/activate` (or `\.venv\\Scripts\\activate` on Windows) then `pip install -r requirements.txt` and `streamlit run app.py`.

---

## Project Structure

```
studymate/
├─ app.py
├─ backend/
│  ├─ __init__.py
│  ├─ config.py
│  ├─ pdf_utils.py
│  ├─ text_processing.py
│  ├─ embeddings_faiss.py
│  ├─ retriever.py
│  └─ llm_watsonx.py
├─ data/
│  ├─ .gitkeep
│  └─ indices/  (auto-created)
├─ requirements.txt
├─ .env.example
└─ README.md
```

---

## app.py

```python
import os
import uuid
import streamlit as st
from backend.config import AppConfig
from backend.pdf_utils import extract_text_from_pdfs
from backend.text_processing import chunk_text
from backend.embeddings_faiss import FaissStore
from backend.retriever import Retriever
from backend.llm_watsonx import WatsonxLLM

st.set_page_config(page_title="StudyMate — PDF Q&A", page_icon="📚", layout="wide")

st.title("📚 StudyMate: PDF‑Based Q&A for Students")
st.caption("Upload one or more PDFs, ask questions in natural language, and get answers grounded in your sources.")

with st.sidebar:
    st.header("⚙️ Settings")
    st.write("Model: IBM watsonx · Mixtral‑8x7B‑Instruct")
    chunk_size = st.slider("Chunk size (chars)", 500, 2000, 1000, step=100)
    chunk_overlap = st.slider("Chunk overlap (chars)", 0, 500, 200, step=50)
    top_k = st.slider("Top‑K passages", 1, 10, 5)
    embedding_model = st.selectbox(
        "Embedding model",
        [
            "sentence-transformers/all-MiniLM-L6-v2",
            "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
            "sentence-transformers/all-mpnet-base-v2",
        ],
        index=0,
    )
    rebuild = st.checkbox("Force rebuild index", value=False, help="Recreate FAISS index from uploaded PDFs")

cfg = AppConfig.from_env()

uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)

if "run_id" not in st.session_state:
    st.session_state.run_id = str(uuid.uuid4())

if uploaded_files:
    with st.spinner("Extracting text from PDFs..."):
        pdf_texts = extract_text_from_pdfs(uploaded_files)
    corpus_text = "\n\n".join(pdf_texts)

    with st.spinner("Chunking text..."):
        chunks = chunk_text(corpus_text, chunk_size=chunk_size, overlap=chunk_overlap)

    index_dir = os.path.join("data", "indices", st.session_state.run_id)
    os.makedirs(index_dir, exist_ok=True)

    store = FaissStore(index_dir=index_dir, model_name=embedding_model)

    if rebuild or not store.has_index():
        with st.spinner("Embedding chunks & building FAISS index (first run may take a minute)..."):
            store.build(chunks)

    retriever = Retriever(store, top_k=top_k)
    llm = WatsonxLLM(cfg)

    st.success(f"Ready! Indexed {len(chunks)} chunks from {len(uploaded_files)} PDFs.")

    question = st.text_input("Ask a question about your PDFs…", placeholder="e.g., What are the key assumptions in the proposed model?")
    ask = st.button("Ask", type="primary")

    if ask and question.strip():
        with st.spinner("Retrieving relevant passages…"):
            results = retriever.search(question)

        context_blocks = []
        sources_ui = []
        for i, r in enumerate(results):
            context_blocks.append(f"[Source {i+1}]\n{r['text']}")
            meta = r.get("metadata", {})
            src = meta.get("source", "Uploaded PDF")
            page = meta.get("page", "?")
            sources_ui.append({
                "label": f"Source {i+1}",
                "source": src,
                "page": page,
                "preview": r["text"][:240].replace("\n", " ") + ("…" if len(r["text"]) > 240 else ""),
            })

        prompt = (
            "You are StudyMate, an academic assistant. Answer the user's question using ONLY the provided sources.\n"
            "Cite sources inline like [Source 1], [Source 2]. If the answer isn't present, say you couldn't find it.\n\n"
            f"Question: {question}\n\n"
            + "\n\n".join(context_blocks)
        )

        with st.spinner("Generating answer with IBM watsonx (Mixtral‑8x7B‑Instruct)…"):
            answer = llm.generate(prompt)

        st.subheader("Answer")
        st.write(answer)

        with st.expander("Sources"):
            for s in sources_ui:
                st.markdown(f"**{s['label']}** — *{s['source']}*, page {s['page']}\n\n> {s['preview']}")

else:
    st.info("Upload at least one PDF to begin.")
```

---

## backend/config.py

```python
import os
from dataclasses import dataclass

@dataclass
class AppConfig:
    watsonx_url: str
    watsonx_api_key: str
    watsonx_project_id: str
    watsonx_model_id: str
    max_new_tokens: int = 512
    temperature: float = 0.2

    @staticmethod
    def from_env():
        # Optional: load .env if python-dotenv installed
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except Exception:
            pass
        return AppConfig(
            watsonx_url=os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com"),
            watsonx_api_key=os.getenv("WATSONX_API_KEY", ""),
            watsonx_project_id=os.getenv("WATSONX_PROJECT_ID", ""),
            watsonx_model_id=os.getenv("WATSONX_MODEL_ID", "mistralai/mixtral-8x7b-instruct-v01-q"),
            max_new_tokens=int(os.getenv("WATSONX_MAX_NEW_TOKENS", "512")),
            temperature=float(os.getenv("WATSONX_TEMPERATURE", "0.2")),
        )
```

---

## backend/pdf\_utils.py

```python
import fitz  # PyMuPDF
from typing import List


def extract_text_from_pdfs(uploaded_files) -> List[str]:
    texts = []
    for f in uploaded_files:
        with fitz.open(stream=f.read(), filetype="pdf") as doc:
            pages = []
            for i, page in enumerate(doc):
                txt = page.get_text("text")
                pages.append(f"[PAGE {i+1}]\n" + (txt or ""))
            texts.append("\n\n".join(pages))
    return texts
```

---

## backend/text\_processing.py

```python
from typing import List

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[dict]:
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end]
        # naive page hint extraction
        page_num = None
        # attempt to read a leading [PAGE X] marker if present
        if chunk.startswith("[PAGE "):
            try:
                page_num = int(chunk.split("]", 1)[0].split(" ")[1])
            except Exception:
                page_num = None
        chunks.append({"text": chunk, "metadata": {"page": page_num, "source": "Uploaded PDF"}})
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks
```

---

## backend/embeddings\_faiss.py

```python
import os
import json
import numpy as np
from typing import List, Dict

import faiss
from sentence_transformers import SentenceTransformer


class FaissStore:
    def __init__(self, index_dir: str, model_name: str):
        self.index_dir = index_dir
        self.model_name = model_name
        self.index_path = os.path.join(index_dir, "index.faiss")
        self.meta_path = os.path.join(index_dir, "meta.jsonl")
        self.model = SentenceTransformer(model_name)
        self.index = None

    def has_index(self) -> bool:
        return os.path.exists(self.index_path) and os.path.exists(self.meta_path)

    def build(self, chunks: List[Dict]):
        texts = [c["text"] for c in chunks]
        metas = [c.get("metadata", {}) for c in chunks]
        embs = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
        dim = embs.shape[1]
        index = faiss.IndexFlatIP(dim)  # cosine if normalized
        index.add(embs.astype(np.float32))
        self.index = index
        os.makedirs(self.index_dir, exist_ok=True)
        faiss.write_index(index, self.index_path)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            for t, m in zip(texts, metas):
                f.write(json.dumps({"text": t, "metadata": m}, ensure_ascii=False) + "\n")

    def _load_index(self):
        if self.index is None:
            self.index = faiss.read_index(self.index_path)
        return self.index

    def search(self, query: str, top_k: int = 5):
        index = self._load_index()
        q_emb = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        D, I = index.search(q_emb, top_k)
        hits = []
        # Load meta lines lazily
        with open(self.meta_path, "r", encoding="utf-8") as f:
            meta_lines = f.readlines()
        for rank, idx in enumerate(I[0]):
            if idx == -1:
                continue
            rec = json.loads(meta_lines[idx])
            rec["score"] = float(D[0][rank])
            hits.append(rec)
        return hits
```

---

## backend/retriever.py

```python
from typing import List, Dict
from .embeddings_faiss import FaissStore

class Retriever:
    def __init__(self, store: FaissStore, top_k: int = 5):
        self.store = store
        self.top_k = top_k

    def search(self, query: str) -> List[Dict]:
        return self.store.search(query, top_k=self.top_k)
```

---

## backend/llm\_watsonx.py

```python
from typing import Optional
from .config import AppConfig

class WatsonxLLM:
    """
    Thin wrapper around IBM watsonx.ai text generation for Mixtral‑8x7B‑Instruct.
    Uses the official `ibm-watsonx-ai` SDK if available; otherwise raises a helpful error.
    """

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        try:
            from ibm_watsonx_ai import Credentials
            from ibm_watsonx_ai.foundation_models import ModelInference
        except Exception as e:
            raise RuntimeError(
                "ibm-watsonx-ai package not installed. Please `pip install ibm-watsonx-ai`"
            ) from e

        creds = Credentials(url=cfg.watsonx_url, api_key=cfg.watsonx_api_key)
        self.model = ModelInference(
            model_id=cfg.watsonx_model_id,
            project_id=cfg.watsonx_project_id,
            credentials=creds,
            params={
                "decoding_method": "greedy",
                "max_new_tokens": cfg.max_new_tokens,
                "temperature": cfg.temperature,
                "repetition_penalty": 1.05,
                "stop_sequences": ["\n\n["],
            },
        )

    def generate(self, prompt: str) -> str:
        # The SDK returns a dict with 'results' list typically containing 'generated_text'
        out = self.model.generate_text(prompt=prompt)
        try:
            return out["results"][0]["generated_text"].strip()
        except Exception:
            return str(out)
```

---

## requirements.txt

```text
streamlit>=1.34
pymupdf>=1.24.0
sentence-transformers>=2.7.0
faiss-cpu>=1.8.0
numpy>=1.26
pandas>=2.2
ibm-watsonx-ai>=1.1.9
python-dotenv>=1.0.1
```

---

## .env.example

```bash
# Copy to .env and fill in your IBM Cloud details
WATSONX_URL=https://us-south.ml.cloud.ibm.com
WATSONX_API_KEY=your_ibm_cloud_api_key
WATSONX_PROJECT_ID=your_watsonx_project_guid
# Mixtral 8x7B Instruct on watsonx (update if your account uses a different id)
WATSONX_MODEL_ID=mistralai/mixtral-8x7b-instruct-v01-q
# Optional tuning
WATSONX_MAX_NEW_TOKENS=512
WATSONX_TEMPERATURE=0.2
```

---

## README.md

````markdown
# StudyMate: PDF‑Based Q&A (Streamlit + FAISS + Watsonx)

StudyMate lets students upload PDFs (textbooks, lecture notes, papers) and ask questions in natural language. It retrieves the most relevant passages and uses IBM watsonx (Mixtral‑8x7B‑Instruct) to generate grounded answers with inline source markers.

## Features
- Conversational Q&A grounded in uploaded PDFs
- Accurate extraction via PyMuPDF
- Semantic search with SentenceTransformers + FAISS
- LLM answers using IBM watsonx Mixtral‑8x7B‑Instruct
- Streamlit UI for local use

## Quickstart
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # and fill in your credentials
streamlit run app.py
````

## IBM watsonx Setup

1. Create an IBM Cloud account and enable watsonx.ai.
2. Create an API key and note your **Project ID** (GUID).
3. Put `WATSONX_URL`, `WATSONX_API_KEY`, and `WATSONX_PROJECT_ID` in `.env`.
4. Ensure you have access to the Mixtral‑8x7B‑Instruct model ID in your region.

## Notes

* This demo keeps everything local except LLM calls to watsonx.
* Indexes are stored under `data/indices/<session-id>` and are rebuilt per session (toggle in sidebar).
* For reproducible answers, temperature is low by default.

## Security & Privacy

Uploaded PDFs are processed in memory. You control where indexes are stored. Avoid uploading confidential content unless you trust your local machine.

## License

MIT

```
```
