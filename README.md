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
Stage A runs them as linear pipelines. Stage B runs the same building blocks as event-driven **LlamaIndex Workflows** (see [Stage B](#-stage-b-event-driven-workflows) below).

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

## 🔀 Stage B: Event-Driven Workflows

The same retriever, reranker and LLM from Stage A, but each one runs inside its own **step**. Steps talk to each other only through **events**, and the type of event a step returns decides where the flow goes next. This lets the system validate input, branch on the result, and retry a weak search.

### Query workflow ([src/query_workflow.py](src/query_workflow.py))

```mermaid
flowchart TD
    S(["StartEvent(question)"]) --> V["validate_question"]
    V -->|"empty / too long"| X1(["StopEvent: invalid_input"])
    V -->|SearchEvent| R["retrieve<br/>top 15, cosine ≥ 0.2"]
    R -->|NoResultsEvent| W["rewrite_query (LLM)"]
    R -->|RetrievedEvent| RR["rerank<br/>Cohere Rerank, top 8"]
    RR -->|"ContextReadyEvent<br/>score ≥ RERANK_CUTOFF"| SY["synthesize (LLM)"]
    RR -->|"LowConfidenceEvent<br/>score < RERANK_CUTOFF"| W
    W -->|"SearchEvent<br/>attempt < MAX_SEARCH_ATTEMPTS"| R
    W -->|"ContextReadyEvent (low)<br/>out of attempts, has candidates"| SY
    W -->|"nothing found"| X2(["StopEvent: not_found"])
    SY --> X3(["StopEvent: answered / low_confidence"])
```

| Step | Input event | Output events | Calls |
|---|---|---|---|
| `validate_question` | `StartEvent` | `SearchEvent` / `StopEvent` | nothing |
| `retrieve` | `SearchEvent` | `RetrievedEvent` / `NoResultsEvent` | Pinecone |
| `rerank` | `RetrievedEvent` | `ContextReadyEvent` / `LowConfidenceEvent` | Cohere Rerank |
| `rewrite_query` | `LowConfidenceEvent` / `NoResultsEvent` | `SearchEvent` / `ContextReadyEvent` / `StopEvent` | Cohere LLM |
| `synthesize` | `ContextReadyEvent` | `StopEvent(QAResult)` | Cohere LLM |

**Validations**
- Question length is checked before any API call (`MIN_QUESTION_CHARS`, `MAX_QUESTION_CHARS`).
- Candidates below the cosine cutoff are dropped. If none are left, the flow goes to `rewrite_query` instead of sending an empty context to the LLM.
- A low rerank score triggers **one rewrite of the query** by the LLM, and a second search. Chunks from all attempts are merged, keeping each chunk's best score.
- The result is a `QAResult` with a `status` (`answered` / `low_confidence` / `not_found` / `invalid_input`), the sources, every query that was tried, and a trace of the steps.

**Event vs State**
- An **event** carries what the *next* step needs: the current query and the nodes it found.
- The **State** (`ctx.store`) holds what lives for the *whole run*: the original question, every query tried, the best candidates from all attempts, and the trace.

### Ingest workflow ([src/ingest_workflow.py](src/ingest_workflow.py))

```mermaid
flowchart LR
    S(["StartEvent(dry_run)"]) --> L["load"]
    L -->|"no files / all empty"| X1(["StopEvent: error"])
    L -->|DocumentsLoadedEvent| C["chunk_documents<br/>drop chunks under 20 chars"]
    C -->|"no chunks"| X2(["StopEvent: error"])
    C -->|NodesReadyEvent| I["index"]
    I -->|"dry_run"| X3(["StopEvent: summary, nothing written"])
    I --> X4(["StopEvent: indexed"])
```

- Empty md files are skipped before embedding.
- Heading-only chunks (under 20 characters) are dropped, because they have no value as search results. On the test project this means 170 → 155 chunks.
- `--dry-run` runs loading and chunking without writing to Pinecone or using embedding calls.

Interactive diagrams of both workflows (generated by `draw_workflow.py`) are in [docs/](docs/).

### Stage A vs Stage B

| | Stage A | Stage B |
|---|---|---|
| Flow | one fixed pipeline | steps connected by events |
| Empty / too-long question | sent to the APIs | stopped before any API call |
| Weak result | answer + warning | query rewrite and a second search, then answer + warning |
| Result | text + sources | `QAResult`: status, sources, queries tried, trace |
| Example: *"which features were added later?"* | partial answer | the rewritten query finds the difficulty-levels spec |

---

## 📁 Project structure

```
md-RAG/
├── src/
│   ├── config.py           # keys, models, retrieval settings, and where each tool keeps its md files
│   ├── loader.py           # file discovery, loading and metadata
│   ├── prepare.py          # Stage A: chunking → embedding → Pinecone
│   ├── query_engine.py     # shared query blocks + Stage A linear query engine
│   ├── ingest_workflow.py  # Stage B: ingestion as a Workflow (with --dry-run)
│   ├── query_workflow.py   # Stage B: query Workflow (validate → retrieve → rerank → rewrite → synthesize)
│   ├── draw_workflow.py    # draws both workflows into docs/
│   └── app.py              # chat UI (Gradio), runs the query Workflow
├── docs/                   # generated workflow diagrams (HTML)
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
| `MAX_SEARCH_ATTEMPTS` | Stage B: how many searches the query workflow may run, including the rewrite (default: `2`; `1` = no retry) |

### 3. Check loading (no API calls)
```bash
python src/loader.py
```
Prints every file that was found, with its tool and document type.

### 4. Build the index
```bash
python src/ingest_workflow.py --dry-run   # load + chunk + validate only, nothing is written
python src/ingest_workflow.py             # build the index
```
Clears the namespace and rebuilds it. Run it again after any change to the md files.

### 5. Start the chat
```bash
python src/app.py
```
Then open the printed URL (usually http://127.0.0.1:7860).

You can also ask questions from the terminal, without the UI. The output includes the trace of the workflow steps:
```bash
python src/query_workflow.py
```

### 6. Draw the workflows (optional)
```bash
python src/draw_workflow.py
```
Writes `docs/query_workflow.html` and `docs/ingest_workflow.html`.

### Running Stage A
The linear Stage A pipeline is kept for comparison:
```bash
python src/prepare.py        # build the index
python src/query_engine.py   # ask from the terminal
```
Each stage is also tagged in git: `git checkout stage-a` / `git checkout stage-b`.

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

- **Static content**: the index is not updated automatically when the md files change. Run `ingest_workflow.py` (or `prepare.py`) again.
- **"List all..." questions**: semantic search returns only the most relevant chunks and does not guarantee full coverage (for example, "list all decisions").
- **Broad or vague questions**: in Stage A, questions like "which features were added later?" often got a partial answer, because the relevant docs (a spec, a plan) are not similar enough to the wording. Stage B improves this with a query rewrite and a second search, but it is still not guaranteed.
- **Recency and time**: semantic search cannot filter by date, and cannot always tell an old guideline from a newer one.

---

## 🗺️ Roadmap

- [x] **Stage A**: semantic query MVP (Loading, Chunking, Embedding, Pinecone, Retrieve, Rerank, Synthesize, Gradio)
- [x] **Stage B**: event-driven architecture with LlamaIndex Workflows, validations and result-based routing (query rewrite and retry)
- [ ] **Stage C**: structured data extraction (decisions, rules, warnings) and a Router that chooses between semantic search and structured retrieval

---

## 🛠️ Tech stack

[LlamaIndex](https://docs.llamaindex.ai/) · [Cohere](https://cohere.com/) (Embeddings, Rerank, LLM) · [Pinecone](https://www.pinecone.io/) · [Gradio](https://www.gradio.app/) · LlamaIndex Workflows
