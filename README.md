# 🔍 CRAG — Corrective Retrieval-Augmented Generation

A production-ready implementation of the **Corrective RAG (CRAG)** pipeline built with LangGraph, LangChain, OpenAI, and Tavily. CRAG improves on standard RAG by evaluating the quality of retrieved documents and automatically falling back to web search when the internal knowledge base is insufficient.

---

## 📌 What is CRAG?

Standard RAG always answers from a vector store, even when the retrieved documents are irrelevant. **CRAG fixes this** by scoring each retrieved chunk and routing the query through one of three paths:

| Verdict | Condition | Sources Used |
|---|---|---|
| ✅ **CORRECT** | At least one chunk scores > 0.7 | Internal PDF only |
| ⚠️ **AMBIGUOUS** | Mixed scores (some above 0.3, none above 0.7) | Internal PDF + Web search merged |
| ❌ **INCORRECT** | All chunks score < 0.3 | Web search only |

---

## Project Structure

```
CRAG/
├── app.py                        # Streamlit GUI entry point
├── main.py                       # CLI entry point
├── Requirements.txt              # All dependencies
├── .env                          # API keys (not pushed to GitHub)
├── .gitignore
│
├── src/                          # Core pipeline modules
│   ├── __init__.py
│   ├── config.py                 # LLM, thresholds, all file paths
│   ├── state.py                  # LangGraph State TypedDict
│   ├── retriever.py              # PDF loader + FAISS vector store (with persistence)
│   ├── cache.py                  # JSON-based query cache
│   ├── evaluator.py              # LLM-based document scorer + verdict logic
│   ├── refiner.py                # Sentence-level context filtering
│   ├── web_search.py             # Query rewriter + Tavily web search
│   ├── generator.py              # Answer generation
│   └── graph.py                  # LangGraph pipeline assembly
│
├── Documents/                    # Place your PDF knowledge base here
│   └── Python-Crash-Course.pdf
│
├── indexes/                      # Auto-created: persisted FAISS index
│   └── faiss_index/
│
├── cache/                        # Auto-created: query answer cache
│   └── query_cache.json
│
└── Testing/                      # Jupyter notebooks used during development
    ├── 1_BasicRAG.ipynb
    ├── 2_RetrievalRefinement.ipynb
    └── 6_Final.ipynb             # Final working notebook (basis for this project)
```

---

## Pipeline Flow

```
User Question
      │
      ▼
  [Retrieve]  ──── FAISS similarity search (k=4 chunks)
      │
      ▼
 [Evaluate]   ──── LLM scores each chunk (0.0 → 1.0)
      │
      ├── CORRECT   ──────────────────────────────────┐
      │                                               │
      ├── AMBIGUOUS ──► [Rewrite Query] ──► [Web Search] ──► [Refine] ──► [Generate]
      │                                               │
      └── INCORRECT ──► [Rewrite Query] ──► [Web Search] ──┘
                                                      │
                                               [Generate]
                                                      │
                                                   Answer
```

### Node Descriptions

| Node | File | Description |
|---|---|---|
| `retrieve` | `retriever.py` | Loads FAISS index from disk (builds on first run), returns top-k chunks |
| `eval_each_doc` | `evaluator.py` | Scores each chunk with an LLM, assigns CORRECT / AMBIGUOUS / INCORRECT verdict |
| `rewrite_query` | `web_search.py` | Rewrites the user question into a concise web search query |
| `web_search` | `web_search.py` | Runs Tavily search, parses results into LangChain Documents |
| `refine` | `refiner.py` | For PDF chunks: sentence-level LLM filtering. For web docs: raw content extraction |
| `generate` | `generator.py` | Produces the final answer using only the refined context |

---

## Features

- **FAISS Index Persistence** — Built once from the PDF, saved to disk. Loads instantly on every subsequent run — no re-embedding.
- **Query Cache** — Answers are cached in `cache/query_cache.json` keyed by a SHA-256 hash of the question. Case-insensitive and whitespace-tolerant. Repeated questions return instantly with zero API calls.
- **Smart Refiner** — PDF chunks go through sentence-level LLM filtering. Web search results bypass filtering (their structure doesn't survive sentence splitting) and are passed directly to the generator.
- **Streamlit GUI** — Full chat interface with color-coded verdict badges, pipeline detail expander, ⚡ cache hit indicator, and sidebar controls.
- **Document-Agnostic** — Swap the PDF in `Documents/` and update `PDF_PATH` in `config.py`. The pipeline adapts automatically.

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/CRAG.git
cd CRAG
```

### 2. Create and Activate a Virtual Environment

```bash
python -m venv myvenv

# Windows
myvenv\Scripts\activate

# macOS / Linux
source myvenv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r Requirements.txt
```

### 4. Set Up Environment Variables

Create a `.env` file in the root of the project:

```env
OPENAI_API_KEY=sk-...
TAVILY_API_KEY=tvly-...
```

- Get your OpenAI API key at [platform.openai.com](https://platform.openai.com)
- Get your Tavily API key at [tavily.com](https://tavily.com)

### 5. Add Your PDF

Place your PDF inside the `Documents/` folder. By default the pipeline uses:

```
Documents/Python-Crash-Course.pdf
```

To use a different PDF, update `PDF_PATH` in `src/config.py`:

```python
PDF_PATH = os.path.join(BASE_DIR, "Documents", "your-file.pdf")
```

> **Note:** Delete the `indexes/faiss_index/` folder whenever you change the PDF so the index is rebuilt from the new document.

---

## ▶️ Running the App

### Streamlit GUI (recommended)

```bash
streamlit run app.py
```

### CLI

```bash
python main.py
```

To change the question in CLI mode, edit the last line of `main.py`:

```python
result = run("Your question here")
```

---

## 🖥️ Streamlit UI Features

| Feature | Description |
|---|---|
| 💬 Chat interface | Full conversation history within a session |
| 🟢🟡🔴 Verdict badges | Color-coded CORRECT / AMBIGUOUS / INCORRECT |
| ⚡ Cache badge | Shown when the answer is served from cache |
| 📋 Pipeline details | Expandable panel showing reason + web search query used |
| 🗑️ Clear Cache | Wipes `query_cache.json` — forces fresh pipeline run on next question |
| 🔄 Clear History | Clears the chat history for the current session |

---

## ⚙️ Configuration

All tuneable parameters live in `src/config.py`:

```python
# LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Verdict thresholds
UPPER_TH = 0.7   # Chunks scoring above this → CORRECT
LOWER_TH  = 0.3  # All chunks below this     → INCORRECT

# Paths
PDF_PATH   = ...  # Path to your PDF
INDEX_DIR  = ...  # Where FAISS index is saved
CACHE_PATH = ...  # Where the query cache is saved
```

Retrieval depth is configured in `src/retriever.py`:

```python
# Number of chunks retrieved per query
search_kwargs={"k": 4}
```

---

## 📦 Key Dependencies

| Package | Purpose |
|---|---|
| `langgraph` | Pipeline graph orchestration |
| `langchain`, `langchain-core` | LLM chains, prompts, document handling |
| `langchain-openai` | OpenAI LLM + embeddings |
| `langchain-community` | FAISS vector store, PDF loader |
| `langchain-tavily` | Tavily web search integration |
| `faiss-cpu` | Vector similarity search |
| `streamlit` | Web UI |
| `pydantic` | Structured LLM outputs |
| `python-dotenv` | `.env` file loading |

---

## 📓 Testing Notebooks

The `Testing/` folder contains all Jupyter notebooks used during development. They represent the **step-by-step evolution** of the CRAG pipeline, each iteration building on the previous one:

| Notebook | Description |
|---|---|
| `1_BasicRAG.ipynb` | Starting point — a basic RAG pipeline with FAISS retrieval and GPT-4o-mini generation, no evaluation or correction |
| `2_RetrievalRefinement.ipynb` | Adds sentence-level decomposition and LLM-based filtering to refine retrieved chunks before generation |
| `3_retrieval_evaluator.ipynb` | Introduces the LLM-based document scorer (`DocEvalScore`) with `UPPER_TH` / `LOWER_TH` thresholds and CORRECT / INCORRECT / AMBIGUOUS verdict routing. Web search stubbed as a fail/ambiguous node |
| `4_web_search_refinement.ipynb` | Plugs in real Tavily web search for the INCORRECT path. Adds `web_docs` to state and the refiner selects between internal docs and web docs based on verdict. No query rewriting yet |
| `5_query_rewrite.ipynb` | Adds the query rewrite node — the user question is rewritten into a concise web search query before hitting Tavily. Introduces `web_query` to state |
| `6_Final.ipynb` | Full working pipeline combining all prior iterations — the direct basis for the structured production project |

---

## 🔒 Security Notes

- **Never commit your `.env` file.** It is listed in `.gitignore`.
- The `indexes/` and `cache/` directories are also gitignored as they are auto-generated at runtime.
- The `Documents/` folder is gitignored by default to avoid pushing large PDF files. Add your PDF manually after cloning.

---

## 📄 License

This project is for educational and research purposes.
