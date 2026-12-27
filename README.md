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
- **Event-driven workflow** (Stage B): input validation, and a query rewrite + second search when the first search is weak.
- **Structured knowledge layer** (Stage C): decisions, rules and warnings are extracted from the docs into JSON, and a **Router** sends list / latest / time questions to a SQL query over them instead of the vector search.

---

## 🏗️ Architecture

The system has two phases: **preparation** (run once) and **querying** (every question).
Stage A runs them as linear pipelines. Stage B runs the same building blocks as event-driven **LlamaIndex Workflows** (see [Stage B](#-stage-b-event-driven-workflows) below). Stage C adds a structured data layer and a Router in front of the search (see [Stage C](#-stage-c-structured-data-extraction-and-routing) below).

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

### 💭 Design discussion

**How should the work be split into steps?**
A step is one decision point or one unit of work with a clear input and output. The test: if a step's result can send the flow in different directions, it deserves its own step, and each direction gets its own event type. In this project:
- `retrieve` and `rerank` are separate, although Stage A ran them as one pipeline. Each one can fail in its own way (no candidates above the cosine cutoff vs. candidates that do not really answer), and each failure leads to a different event.
- `validate_question` is separate, so invalid input stops before any API call.
- `rewrite_query` is the one step that decides between "search again", "answer with what we have" and "give up".
- What was *not* split: embedding the question is part of `retrieve`, and the cosine filter is part of it too. Nothing branches between them, so a separate step would only add events without adding decisions.

**Does a step have to call an LLM?**
No. A step is a unit of work, not an LLM call. In the query workflow, only `rewrite_query` and `synthesize` call the LLM in Stage B (Stage C adds `route`, `structured_query` and `structured_answer`). `validate_question`, `retrieve` and `rerank` do not, and the whole ingest workflow has no LLM call at all. Steps without an LLM are fast, free and deterministic, so checks belong there: a question that is too short is rejected by plain Python, not by asking a model.

**Is State needed here?**
Yes, because of the retry loop. Without a loop, each step could get everything from the event before it. With a loop:
- `synthesize` must answer the **original** question, not the rewritten search query.
- `rewrite_query` must know which queries were already tried, so it does not repeat one.
- The good chunks from the first attempt must not be lost when the second attempt runs, so candidates from all attempts are merged, keeping the best score of each.

The State is per run (`ctx.store`), so two users asking at the same time do not see each other's data. A global variable would break that.

**What goes in an event, and what goes in the State?**
- **Event**: what the *next* step needs right now. It lives for one hop. Examples: `query`, `attempt`, `nodes`, `top_score`.
- **State**: what several steps, or the next iteration of the loop, need. It lives for the whole run. Examples: `question`, `queries_tried`, `candidates`, `trace`, and in Stage C `route` and `sql`.
- A rule of thumb that came up while writing the code: if a value would have to be copied through every event in the chain only so that a step far away can read it, it belongs in the State.

---

## 🧱 Stage C: Structured Data Extraction and Routing

### The problem
Semantic search returns the **top-k most similar chunks**. Some questions need something else:

| Question type | Example | Why vector search is not enough |
|---|---|---|
| Complete list | "List all the technical decisions in the project" | top-8 chunks cannot cover ~50 decisions spread across 11 files |
| Latest | "What is the current guideline for RTL?" | an old and a new version are equally "similar"; vectors have no notion of "newer" |
| Time range | "What was marked sensitive in the last week?" | "last week" is a hard condition, not a meaning |

### The solution
1. **Extract** (offline): an LLM reads every md file and fills in a fixed schema of **decisions, rules and warnings**. The items are saved in `data/knowledge.json`.
2. **Route** (every question): a Router decides whether the question needs semantic search or the structured data.
3. **Query**: for structured questions, the LLM writes a SQL query over the extracted items. The query is validated and run, and the LLM writes the final answer from the rows.

```mermaid
flowchart TD
    subgraph OFF["extract.py (offline)"]
        MD[".md files"] -->|"LLMTextCompletionProgram<br/>+ Pydantic schema"| KJ[("data/knowledge.json<br/>decisions / rules / warnings")]
    end
    Q(["question"]) --> V["validate_question"]
    V -->|RouteEvent| RT{"route<br/>LLMSingleSelector"}
    RT -->|"semantic<br/>SearchEvent"| SEM["retrieve → rerank → (rewrite) → synthesize<br/>(Stage B)"]
    RT -->|"structured<br/>StructuredQueryEvent"| SQ["structured_query<br/>LLM writes SQL → validate → run"]
    KJ -.->|"loaded into in-memory SQLite"| SQ
    SQ -->|"rows<br/>StructuredResultEvent"| SA["structured_answer (LLM)"]
    SQ -->|"invalid SQL twice / 0 rows<br/>SearchEvent (fallback)"| SEM
    SA --> A(["answer + sources + SQL"])
    SEM --> A
```

### Schema ([src/schema.py](src/schema.py))

Three item types, each a Pydantic model. The field descriptions are part of the prompt, so they tell the LLM exactly what to fill in.

| Type | Fields | Example |
|---|---|---|
| `decisions` | `title`, `summary`, `reason`, `status` (active / superseded), `decided_on`, `tags` | "Use Vite instead of Create React App" |
| `rules` | `rule`, `scope`, `notes`, `tags` | "Screens in Hebrew or Arabic must be RTL" |
| `warnings` | `area`, `message`, `severity` (high / medium / low), `tags` | "`shuffle()`: do not change without statistical testing" |

Every item also gets an `id` (`dec-001`), a `source` (`tool`, `file`, `anchor` = the heading) and `observed_at` (the date written next to it, or else the file's last-modified date). The file follows the layout from the assignment:

```json
{
  "schema_version": "1.0",
  "generated_at": "...",
  "sources": [{ "tool": "kiro", "files": [{ "path": ".kiro/steering/ui-guidelines.md", "last_modified": "...", "hash": "sha256:..." }] }],
  "items": {
    "rules": [{
      "id": "rule-040",
      "rule": "Screens in Hebrew or Arabic must be RTL.",
      "scope": "rtl",
      "notes": "Numbers, code, and file paths remain LTR.",
      "tags": ["rtl"],
      "source": { "tool": "kiro", "file": ".kiro/steering/ui-guidelines.md", "anchor": "RTL" },
      "observed_at": "2026-12-07"
    }]
  }
}
```

On the test project: **11 files → 53 decisions, 48 rules, 28 warnings**.

### Key design decisions (Stage C)

- **A fixed tag vocabulary.** Free tags drift ("rtl", "RTL", "right-to-left"), and a structured filter like `tags LIKE '%,rtl,%'` would then miss items without any error. Tags outside the list are dropped.
- **All extracted text in English.** The docs mix Hebrew and English. One language makes `LIKE` searches reliable; the LLM translates the question's keywords when it writes SQL.
- **`LLMTextCompletionProgram`, not `structured_predict`.** With Cohere, `structured_predict` uses function calling, and Cohere's v1 tool calls cannot describe nested objects (a list of `Decision`): the lists came back as strings. The text-completion program puts the JSON schema in the prompt and validates the result with Pydantic.
- **Validators fix the LLM's mistakes.** The LLM once returned the date `2025-01-XX`; `decided_on` accepts only real `YYYY-MM-DD` dates. A wrong date is worse than none, because it sorts and filters silently.
- **Incremental extraction.** Each file's `sha256` is stored; unchanged files are not sent to the LLM again.
- **JSON as the source of truth, SQLite for querying.** JSON is readable and can be committed and diffed. At startup it is loaded into an in-memory SQLite database, because SQL is a language the LLM writes well (filters, `ORDER BY`, `UNION`, date math).
- **The Router is `LLMSingleSelector`** with a description per route. The descriptions say which questions fit, with examples ("complete list", "latest", "last week"). If the selector's output cannot be parsed, the default is semantic search.
- **LLM-written SQL is never trusted:** `validate_sql` allows only a single `SELECT`, the database is `PRAGMA query_only`, and it is an in-memory copy rebuilt from the JSON on every start.
- **Validation-based routing.** Invalid SQL gets one retry with the error message. Valid SQL with 0 rows does not answer "not found": the flow falls back to the semantic search (`route = structured->semantic`).

### Example results (test project)

| Question | Route | Result |
|---|---|---|
| "List all the technical decisions in the project" | structured | all decisions returned by SQL, listed by topic with their tool and file |
| "What is the current guideline for RTL?" | structured | 7 rules from Kiro and Claude Code, with a note that their dates are equal |
| "What was marked sensitive in the last week?" | structured | `WHERE observed_at >= date(today, '-7 day')` → all warnings |
| "What is the main color chosen for the design?" | semantic | rerank 0.93, and the purple vs. gradient contradiction is pointed out |

During development, the RTL question first produced SQL with an extra `scope = 'ui'` filter and returned 0 rows. The workflow fell back to semantic search and still answered correctly. One prompt line ("do not add filters the question does not mention") then made the structured route return 7 rules.

---

## 📂 Working with several projects

The chat can work on more than one source project. A dropdown above the chat chooses the project, and the agent then answers **only from that project's documentation**. Changing the project starts a new conversation, so answers from different projects never mix.

### How it works ([src/projects.py](src/projects.py))
Each project gets its own copy of every piece of data:

| Data | Where it is kept |
|---|---|
| Vectors | Pinecone namespace `<PINECONE_NAMESPACE>-<name>` (for example `agent-docs-memory-card-game`) |
| Structured data | `data/<name>/knowledge.json` |
| Workflow | built the first time the project is used, then cached in memory |

### Adding a project from the chat
Open **➕ הוספת פרויקט** under the project dropdown:
1. Enter a **name** (letters, digits, `-` and `_` only) and paste the **folder path** of a project that has Claude Code or Kiro md files.
2. **🔍 בדיקה** checks the name and the folder and counts the md files. It reads from disk only, with no API call.
3. **➕ הוספה ובניית אינדקס** saves the project to `projects.json`, runs the ingest workflow and selects the new project. If the index build fails, the project is removed from the list again.
4. Optional: tick the checkbox to also extract the structured data. This makes one LLM call per file, so it is off by default.

The first time a project is added, `projects.json` is created with the existing project as `default`. A project named `default` keeps the original `agent-docs` namespace and `data/knowledge.json`, so nothing needs to be rebuilt.

> The app runs on `127.0.0.1` and reads local folders by path. Do not run it with `share=True`: anyone with the link could then make the server read folders on your machine.

### Adding a project by hand
1. Copy `projects.example.json` to `projects.json` and list your projects as `"name": "path"`. `projects.json` is in `.gitignore`, because it holds local paths.
2. Build each project's data. Every script takes `--project NAME`:
   ```bash
   python src/projects.py                                  # list the projects and whether their data exists
   python src/ingest_workflow.py --project another-project
   python src/extract.py --project another-project
   ```
3. Restart `python src/app.py`.

Without `--project`, a script uses the first project in the file.

**No `projects.json`?** Everything works as before: one project called `default`, taken from `PROJECT_PATH`.

---

## 📁 Project structure

```
md-RAG/
├── src/
│   ├── config.py           # keys, models, retrieval settings, and where each tool keeps its md files
│   ├── projects.py         # the projects list (projects.json) → path, namespace, knowledge file per project
│   ├── loader.py           # file discovery, loading and metadata
│   ├── prepare.py          # Stage A: chunking → embedding → Pinecone
│   ├── query_engine.py     # shared query blocks + Stage A linear query engine
│   ├── ingest_workflow.py  # Stage B: ingestion as a Workflow (with --dry-run)
│   ├── query_workflow.py   # Stages B+C: query Workflow (validate → route → semantic search or SQL → answer)
│   ├── schema.py           # Stage C: Pydantic schema (decisions / rules / warnings) + tag vocabulary
│   ├── extract.py          # Stage C: structured extraction, md → data/knowledge.json
│   ├── structured_store.py # Stage C: knowledge.json → in-memory SQLite, SQL validation
│   ├── draw_workflow.py    # draws both workflows into docs/
│   └── app.py              # chat UI (Gradio), runs the query Workflow
├── data/
│   ├── knowledge.json      # Stage C: the extracted structured data (single-project mode)
│   └── <name>/knowledge.json  # the same, per project, when projects.json is used
├── docs/                   # generated workflow diagrams (HTML)
├── .env.example
├── projects.example.json   # template for projects.json (several projects)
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

### 5. Extract the structured data (Stage C)
```bash
python src/extract.py          # only files that changed since the last run
python src/extract.py --full   # re-extract every file
```
One LLM call per changed file. Writes `data/knowledge.json`. The repo already includes a `knowledge.json` for the test project, so this step is needed only for your own docs. Without the file, the app still works with semantic search only.

To look at the data by hand, you can also run SQL against it directly:
```bash
python src/structured_store.py
```

### 6. Start the chat
```bash
python src/app.py
```
Then open the printed URL (usually http://127.0.0.1:7860).

You can also ask questions from the terminal, without the UI. The output includes the trace of the workflow steps (which route was chosen, and the SQL that ran):
```bash
python src/query_workflow.py
```

### 7. Draw the workflows (optional)
```bash
python src/draw_workflow.py
```
Writes `docs/query_workflow.html` and `docs/ingest_workflow.html`.

### 8. Try the project selector
The feature is on the `feature/project-selector` branch:
```bash
git checkout feature/project-selector
python src/app.py
```
A quick test with a small demo project (a few Cohere calls):
1. Create a folder, for example `C:\demo-proj`, with one `CLAUDE.md` file:
   ```markdown
   # Demo
   The primary color of this project is green (#16A34A).
   ```
2. In the chat, open **➕ הוספת פרויקט**. Enter the name `demo` and the path `C:\demo-proj`.
3. Click **🔍 בדיקה**. It should report 1 md file found.
4. Click **➕ הוספה ובניית אינדקס** and wait for "✅ הפרויקט demo נוסף ונבחר".
5. Ask "What is the primary color?". The answer should be **green**, taken only from the demo project.
6. Choose `default` in the dropdown. The chat is cleared, and the same question answers from the original project.

From the terminal, every script takes `--project NAME` (see [Working with several projects](#-working-with-several-projects)):
```bash
python src/projects.py                         # list the projects and whether their data exists
python src/query_workflow.py --project demo    # ask about one project, without the UI
```

> Adding a project creates `projects.json` in the repo root. It is in `.gitignore`, because it holds local paths.

### Running Stage A
The linear Stage A pipeline is kept for comparison:
```bash
python src/prepare.py        # build the index
python src/query_engine.py   # ask from the terminal
```
Each stage is also tagged in git: `git checkout stage-a` / `git checkout stage-b` / `git checkout stage-c`.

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

**List, latest and time questions (Stage C: routed to the structured data)**
- List all the technical decisions made in the project.
- What is the current guideline for using RTL in the UI?
- What was marked as sensitive / do-not-touch in the last week?
- Which rules does Kiro define that Claude Code does not?

**Out-of-scope question (the app should say the docs have no such information)**
- What is the capital of France?

---

## ⚠️ Known limitations

- **Static content**: the index is not updated automatically when the md files change. Run `ingest_workflow.py` (or `prepare.py`) again.
- **Broad or vague questions**: in Stage A, questions like "which features were added later?" often got a partial answer, because the relevant docs (a spec, a plan) are not similar enough to the wording. Stage B improves this with a query rewrite and a second search, but it is still not guaranteed.
- **Dates in the test data**: all md files of the test project were saved on the same day, and few items have a written date. "Latest" and "last week" questions therefore return every matching item, and the answer says that the dates are equal. The mechanism works, but the data has no time information. Taking each file's date from `git log` would fix this.
- **Long lists are shortened by the LLM**: the SQL returns every matching row, but when there are dozens of rows, the final LLM answer sometimes merges or skips items.
- **Extraction is not deterministic**: re-running `extract.py --full` can give slightly different items (for example 52 vs. 53 decisions). `knowledge.json` is committed so results stay stable until the next extraction.
- **The schema covers three item types only**: a question about something outside it (for example "which features were added later?") may be routed to the structured data and get a weaker answer than the semantic search would give.
- **Router mistakes**: questions with clear signals ("all", "latest", "last week") are routed well; ambiguous ones can go either way.

---

## 🔍 Reflection

**Which questions can the agent still not answer well?**
- Questions about change over time ("was the DB structure changed in the last month?", "which fields were added or removed?"). The md files describe the current state, not a history of changes, and in the test project they were all saved on the same day. Answering these would need history: git commits of the documented project, or extraction that stores one version per run.
- Very long lists: the SQL returns every row, but the final LLM answer may still merge or skip items.
- Questions that fall between the schema's three item types, such as "which features were added later?".

**Does the agent always know which kind of search to use?**
Mostly. Questions with clear words ("all", "list", "latest", "last week") go to the structured data, and questions about one topic ("what is the main color?", "how do I run it?") go to semantic search. The mistakes are on vague questions: "which features were added later?" was routed to the structured data, which has no "feature" type, and got a weaker answer than Stage B's query rewrite gave. The fallback (0 rows → semantic search) limits the damage only when the SQL returns nothing. It does not help when the SQL returns rows that only partly answer the question.

**Which kinds of questions or wording make it fail?**
- Typos and very short wording, such as "מה פיצרים שהוספו אחכ?". Stage B's query rewrite exists because of exactly this question.
- Broad questions ("what do I need to know as a developer?"): no single chunk answers them, so their rerank score is near zero, the same as an unrelated question.
- Questions that assume information the docs do not have (dates, history, who made a change).

**What would I add or upgrade?**
- File dates from `git log` instead of the file system, so "latest" and "last week" questions get real answers.
- Automatic sync: watch the md files and re-index and re-extract only what changed. The extraction is already incremental by `sha256`; the vector index is not yet.
- More item types in the schema (features, dependencies, environment variables), and an `item_type` the Router can see.
- A small evaluation set of questions with expected routes and answers, to measure the effect of every prompt change instead of checking by hand.
- A deterministic list in the answer for long results (the rows themselves), next to the LLM's summary.

**Did a small change ever change the quality a lot?**
Yes, three times:
1. **One cutoff line broke every broad question.** A `SimilarityPostprocessor(0.1)` after the rerank made "what do I need to know as a developer?" always return "not found". Broad and unrelated questions both scored about 0.000, so no threshold could separate them. Turning the score into a warning and a retry trigger, instead of a filter, fixed it.
2. **One prompt line took the RTL question from 0 rows to 7.** The LLM that writes SQL added a filter nobody asked for (`scope = 'ui'`). Adding "do not add filters the question does not mention" fixed it. The fallback to semantic search had hidden the problem from the user; only the trace showed it.
3. **One API choice decided whether extraction worked at all.** `structured_predict` (function calling) returned the lists as strings with Cohere; switching to `LLMTextCompletionProgram` fixed it without any change to the schema.

---

## 🗺️ Roadmap

- [x] **Stage A**: semantic query MVP (Loading, Chunking, Embedding, Pinecone, Retrieve, Rerank, Synthesize, Gradio)
- [x] **Stage B**: event-driven architecture with LlamaIndex Workflows, validations and result-based routing (query rewrite and retry)
- [x] **Stage C**: structured data extraction (decisions, rules, warnings) and a Router that chooses between semantic search and structured retrieval (text-to-SQL)
- [x] **Project selector**: several source projects, each with its own namespace and structured data, chosen from the chat

---

## 🛠️ Tech stack

[LlamaIndex](https://docs.llamaindex.ai/) · [Cohere](https://cohere.com/) (Embeddings, Rerank, LLM) · [Pinecone](https://www.pinecone.io/) · [Gradio](https://www.gradio.app/) · LlamaIndex Workflows · SQLite
