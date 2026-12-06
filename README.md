# 🔎 md-RAG: Ask Questions About Your AI Coding Tools' Documentation

Agentic coding tools like **Claude Code** and **Kiro** keep writing their own `md` files while they work: instructions, specs, plans, decisions and warnings. Each tool stores them in its own folders and structure, and in practice almost nobody reads them.

**md-RAG** collects the md files of every tool into a single knowledge layer and lets you ask questions about it in free text (English or Hebrew) through a chat interface. Every answer comes with its sources: which tool, which file and which section.

It is useful for developers who want to understand what their AI tools rely on when they make decisions, and for new team members who want to understand "what's going on here".

---

## ✨ Features

- **Multi-tool loading**: Claude Code (`CLAUDE.md`, `.claude/**`), Kiro (`.kiro/steering`, `.kiro/specs`) and shared project docs (`README.md`, `docs/`).
- **Metadata on every chunk**: tool, path, document type (memory / commands / plans / steering / spec-design ...), document title, heading path inside the file and last-modified date.
- **Multilingual semantic search**: a question in Hebrew finds documentation in English, and vice versa.
- **Rerank with a confidence indicator**: candidates are re-ordered by a cross-encoder, and the best ones reach the LLM. When even the best chunk scores low, the answer is shown with a low-confidence warning.
- **Grounded answers**: the LLM answers only from the retrieved chunks, in the language of the question. When the documentation has no answer, it says so instead of making something up.
- **Contradiction detection**: the LLM is instructed to point out cases where different tools say contradicting things.

---

## 🏗️ Architecture

The system has two phases: **preparation** (run once) and **querying** (every question).

```mermaid
flowchart LR
    subgraph PREP["prepare.py: data preparation (run once)"]
        A[".md files<br/>Claude Code / Kiro / shared"] -->|SimpleDirectoryReader<br/>+ FlatReader| B["Documents<br/>+ metadata"]
        B -->|MarkdownNodeParser<br/>→ SentenceSplitter| C["Nodes (chunks)"]
        C -->|CohereEmbedding<br/>embed-multilingual-v3.0| D["Vectors (1024)"]
        D -->|VectorStoreIndex| E[("Pinecone")]
    end

    subgraph QUERY["app.py: querying (every question)"]
        Q["Question"] -->|embed| R["Retriever<br/>top 15"]
        E -.-> R
        R --> P1["Similarity cutoff<br/>cosine ≥ 0.2"]
        P1 --> P2["Cohere Rerank<br/>top 8"]
        P2 --> S["Response Synthesizer<br/>Cohere LLM"]
        S --> C{"best rerank score<br/>< RERANK_CUTOFF?"}
        C -->|no| ANS["Answer + sources"]
        C -->|yes| W["Low-confidence warning<br/>+ answer + sources"]
    end
```

| Stage | LlamaIndex component | File |
|---|---|---|
| Loading | `SimpleDirectoryReader` + `FlatReader` | [src/loader.py](src/loader.py) |
| Chunking | `MarkdownNodeParser` → `SentenceSplitter(512, 50)` | [src/prepare.py](src/prepare.py) |
| Embedding | `CohereEmbedding` (`embed-multilingual-v3.0`) | [src/prepare.py](src/prepare.py) |
| Indexing + storage | `VectorStoreIndex` + `PineconeVectorStore` | [src/prepare.py](src/prepare.py) |
| Retrieve | `VectorIndexRetriever` | [src/query_engine.py](src/query_engine.py) |
| Postprocessing | `SimilarityPostprocessor`, `CohereRerank` | [src/query_engine.py](src/query_engine.py) |
| Synthesizing | `get_response_synthesizer` + custom `PromptTemplate` | [src/query_engine.py](src/query_engine.py) |
| UI | `gradio.ChatInterface` | [src/app.py](src/app.py) |

### Key design decisions

- **`FlatReader` instead of the default md reader**: it loads the markdown as-is, so `MarkdownNodeParser` can split by headings and keep `header_path`.
- **Two-level chunking**: first by document structure (headings), then a size limit for long sections.
- **Multilingual models** (embedding and rerank): the documentation mixes Hebrew and English.
- **Metadata included in the embedding**: `tool`, `doc_type`, `doc_title` and `header_path` improve retrieval ("what does Kiro say about..."). The full path and date are excluded because they are noise.
- **Wide retrieve, then narrow rerank**: fast vector search brings candidates, and an accurate cross-encoder picks the best of them.
- **The rerank score is an indicator, not a filter**: an early version dropped every chunk below a rerank score of 0.1. Broad questions ("what do I need to know as a developer?") then always got "not found", because no single chunk answers them on its own and they score close to 0, the same as unrelated questions. A threshold cannot separate the two cases, so the chunks are always passed to the LLM. The prompt handles questions the docs can't answer, and a low score only adds a warning.

---

## 📁 Project structure

```
md-RAG/
├── src/
│   ├── config.py         # keys, models, and where each tool keeps its md files
│   ├── loader.py         # file discovery, loading and metadata
│   ├── prepare.py        # chunking → embedding → Pinecone
│   ├── query_engine.py   # retrieve → rerank → synthesize
│   └── app.py            # chat UI (Gradio)
├── .env.example
├── requirements.txt
└── README.md
```

---

## 🚀 Installation and usage

### Requirements
- Python 3.11+ (tested on 3.13)
- A [Cohere](https://dashboard.cohere.com/api-keys) API key (a trial key is enough)
- A [Pinecone](https://app.pinecone.io/) API key (the free tier is enough; the index is created automatically)
- A project that was developed with Claude Code and/or Kiro and contains their md files

### 1. Install dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment variables
Copy `.env.example` to `.env` and fill in:

| Variable | Description |
|---|---|
| `COHERE_API_KEY` | Cohere API key |
| `PINECONE_API_KEY` | Pinecone API key |
| `PROJECT_PATH` | Path to the project folder that contains `.claude/`, `.kiro/` and `CLAUDE.md` |
| `PINECONE_INDEX_NAME` | Index name (default: `md-rag`) |
| `PINECONE_NAMESPACE` | Namespace inside the index (default: `agent-docs`) |
| `EMBED_MODEL` / `RERANK_MODEL` / `LLM_MODEL` | Cohere models |
| `RERANK_CUTOFF` | Below this best rerank score, the answer is marked as low confidence (default: `0.1`) |

### 3. Check loading (no API calls)
```bash
python src/loader.py
```
Prints every file that was found, with its tool and document type.

### 4. Build the index
```bash
python src/prepare.py
```
Clears the namespace and rebuilds it. Run it again after any change to the md files.

### 5. Start the chat
```bash
python src/app.py
```
Then open the printed URL (usually http://127.0.0.1:7860).

You can also ask questions from the terminal, without the UI:
```bash
python src/query_engine.py
```

---

## 💬 Example questions

**Setup and structure**
- How do I install and run the system?
- What is the project's folder structure?
- What is the process for releasing a new version?

**Design and UI**
- What is the main color chosen for the design?
- What guidelines exist for RTL?
- Which languages is the UI translated into?

**Decisions, warnings and consistency**
- Which component was marked as especially sensitive?
- What decisions were made in the difficulty-levels spec?
- Do Claude Code and Kiro contradict each other about the default language?

**Broad questions (answered from several chunks, may show a low-confidence warning)**
- What do I need to know as a developer on this project?
- What are the critical settings for continuing work on this project?

**Out-of-scope question (the app should say the docs have no such information)**
- What is the capital of France?

---

## ⚠️ Known limitations

- **Static content**: the index is not updated automatically when the md files change. Run `prepare.py` again.
- **"List all..." questions**: semantic search returns only the most relevant chunks and does not guarantee full coverage (for example, "list all decisions").
- **Broad or vague questions**: questions like "which features were added later?" may get a partial answer. The relevant docs (a spec, a plan) are not similar enough to the wording, so they are not retrieved.
- **Recency and time**: semantic search cannot filter by date, and cannot always tell an old guideline from a newer one.

---

## 🗺️ Roadmap

- [x] **Stage A**: semantic query MVP (Loading, Chunking, Embedding, Pinecone, Retrieve, Rerank, Synthesize, Gradio)
- [ ] **Stage B**: event-driven architecture with LlamaIndex Workflows, validations and result-based routing
- [ ] **Stage C**: structured data extraction (decisions, rules, warnings) and a Router that chooses between semantic search and structured retrieval

---

## 🛠️ Tech stack

[LlamaIndex](https://docs.llamaindex.ai/) · [Cohere](https://cohere.com/) (Embeddings, Rerank, LLM) · [Pinecone](https://www.pinecone.io/) · [Gradio](https://www.gradio.app/)
