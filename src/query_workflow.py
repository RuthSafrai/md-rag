"""
The query pipeline as an event-driven Workflow.
Stage B: validate -> retrieve -> rerank -> (rewrite + retry) -> synthesize.
Stage C: a Router step sends list / latest / time questions to the structured data
         (data/knowledge.json, see extract.py) instead of the vector search.

    StartEvent(question)
        |
    [validate_question] --invalid--> StopEvent (message to the user)
        | RouteEvent
        v
    [route] (LLMSingleSelector) --structured--> [structured_query] (LLM writes SQL)
        | semantic                                 |  rows          | error / 0 rows
        |                                          v                | (fallback)
        |                              [structured_answer] (LLM)    |
        |                                          |                |
        |                                   StopEvent(QAResult)     |
        | SearchEvent(query, attempt=1)  <--------------------------+
        v
    [retrieve] --nothing above cosine cutoff--> NoResultsEvent ---+
        | RetrievedEvent                                          |
        v                                                         v
    [rerank] --best score < RERANK_CUTOFF--> LowConfidenceEvent -> [rewrite_query]
        | ContextReadyEvent(confidence="high")                    |  |  |
        |                                       SearchEvent(attempt+1)  |  StopEvent
        |                                     (back to retrieve)        |  (nothing found)
        v                                                               |
    [synthesize] <------- ContextReadyEvent(confidence="low") ---------+
        |
    StopEvent(QAResult)

Events carry what the NEXT step needs (the current query, the nodes it found).
The State (ctx.store) holds what lives for the whole run: the original question,
every query tried, the best nodes found across all attempts, and a trace.
"""
import asyncio
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import date

from llama_index.core import PromptTemplate
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core.selectors import LLMSingleSelector
from llama_index.core.tools import ToolMetadata
from llama_index.core.workflow import Context, Event, StartEvent, StopEvent, Workflow, step

from config import (
    COSINE_CUTOFF, MAX_QUESTION_CHARS, MAX_SEARCH_ATTEMPTS, MAX_SQL_ROWS,
    MIN_QUESTION_CHARS, RERANK_CUTOFF, RERANK_TOP_N,
)
from projects import get_project, project_arg
from query_engine import QueryComponents, build_components, format_sources
from structured_store import SCHEMA_DESCRIPTION, StructuredStore, clean_sql


# ============================================================== Events
class RouteEvent(Event):
    """A valid question, waiting for the Router to pick semantic or structured."""
    question: str


class StructuredQueryEvent(Event):
    """The Router chose the structured data: write and run a SQL query."""
    question: str


class StructuredResultEvent(Event):
    """The SQL query returned rows."""
    sql: str
    rows: list[dict]


class SearchEvent(Event):
    """Run a vector search with this query (the original question or a rewrite)."""
    query: str
    attempt: int


class RetrievedEvent(Event):
    """The vector search found candidates above the cosine cutoff."""
    query: str
    attempt: int
    nodes: list[NodeWithScore]


class NoResultsEvent(Event):
    """The vector search found nothing above the cosine cutoff."""
    query: str
    attempt: int


class LowConfidenceEvent(Event):
    """Candidates were found, but none of them really answers the query."""
    query: str
    attempt: int
    top_score: float


class ContextReadyEvent(Event):
    """We have the chunks to answer with. confidence is "high" or "low"."""
    nodes: list[NodeWithScore]
    confidence: str


# ============================================================== Result
@dataclass
class QAResult:
    answer: str
    status: str                       # answered | low_confidence | not_found | invalid_input
    sources: list[NodeWithScore] = field(default_factory=list)
    queries_tried: list[str] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)
    route: str = "semantic"           # semantic | structured | structured->semantic
    sql: str | None = None            # the SQL that was run (structured route)
    rows: list[dict] = field(default_factory=list)   # its result rows = the sources


REWRITE_PROMPT = PromptTemplate(
    "You help search the documentation of a software project. The docs are md files "
    "written by AI coding tools: CLAUDE.md, .claude/commands, .claude/plans, "
    ".kiro/steering (product, tech, structure, ui-guidelines) and .kiro/specs "
    "(requirements, design, tasks), plus README.md.\n"
    "A vector search with the queries below did not find a passage that answers the "
    "user's question.\n"
    "User question: {question}\n"
    "Queries already tried:\n{tried}\n"
    "Write ONE new search query in English that approaches the question from a "
    "different angle: use concrete technical terms and the names of the documents or "
    "sections likely to contain the answer. Fix typos. Return only the query text."
)


# ---------------------------------------------------------- Stage C prompts
# The Router chooses by these descriptions, so they say WHICH questions fit, with examples.
ROUTES = [
    ToolMetadata(
        name="semantic",
        description=(
            "Search the documentation text. Use for questions about how something works, "
            "how to do something, explanations, setup and commands, or what the docs say "
            "about one specific topic. Example: 'How do I run the project?', "
            "'What is the primary color?', 'How does the shuffle work?'"
        ),
    ),
    ToolMetadata(
        name="structured",
        description=(
            "Query a database of items extracted from the docs: decisions, rules/guidelines "
            "and warnings/sensitive areas, each with tool, file and date. Use when the "
            "question needs a COMPLETE LIST ('all decisions', 'which rules exist'), the "
            "LATEST or current version of a guideline, a TIME range ('last week', 'since'), "
            "counting, or comparing tools. Example: 'List all technical decisions', "
            "'What is the latest RTL guideline?', 'What was marked sensitive last week?'"
        ),
    ),
]

TEXT_TO_SQL_PROMPT = PromptTemplate(
    "Write ONE SQLite SELECT query that answers the question from these tables.\n"
    "{schema}\n"
    "Today is {today}.\n"
    "Rules:\n"
    "- The data is in English. Translate the question's keywords to English.\n"
    "- Search by topic with tags LIKE '%,tag,%' OR a text column LIKE '%keyword%'. "
    "Prefer wide matching: missing an item is worse than an extra one.\n"
    "- Filter only on what the question asks. Do not add filters on scope, severity or "
    "tags that the question does not mention. 'All decisions' means no topic filter.\n"
    "- Select only the columns needed to answer, plus tool, file, section and observed_at "
    "(not id or tags).\n"
    "- 'latest' / 'current': ORDER BY observed_at DESC (do not LIMIT to 1, ties are common).\n"
    "- Time ranges: compare observed_at with date('{today}', '-7 day') etc.\n"
    "- 'all decisions': WHERE status = 'active' unless asked for superseded ones too.\n"
    "- To search several tables, use UNION ALL with the same column list (cast missing ones as NULL).\n"
    "{error}"
    "Question: {question}\n"
    "Return only the SQL, no explanation."
)

STRUCTURED_ANSWER_PROMPT = PromptTemplate(
    "You answer questions about a software project from a database of items that were "
    "extracted from its documentation (decisions, rules, warnings).\n"
    "The query below returned {count} rows. They are the COMPLETE result for the question.\n"
    "SQL: {sql}\n"
    "Rows (JSON):\n{rows}\n"
    "Rules:\n"
    "- Answer in the language of the question (Hebrew question -> Hebrew answer).\n"
    "- List EVERY item, one short line each, with the tool and file in parentheses. "
    "Do not skip or summarize items: the user asked for a complete answer. After merging "
    "duplicates, the list should still have close to {count} lines. "
    "If there are more than 15 items, group them under topic headings.\n"
    "- Merge duplicates (the same item from several files) and mention all sources.\n"
    "- If tools contradict each other, point out the contradiction.\n"
    "- For 'latest' questions use observed_at. If the dates are equal, say that the docs "
    "do not show which one is newer.\n"
    "- Use only the rows.\n"
    "Question: {question}\n"
    "Answer: "
)


# ============================================================== Workflow
class DocsQAWorkflow(Workflow):
    def __init__(self, components: QueryComponents | None = None,
                 store: StructuredStore | None = None, **kwargs):
        # components=None is allowed so the workflow can be drawn without API keys
        super().__init__(**kwargs)
        self.c = components
        self.store = store                                  # None = semantic search only
        self.selector = LLMSingleSelector.from_defaults(llm=components.llm) if components else None

    # ---------------------------------------------------------- helpers
    @staticmethod
    async def _trace(ctx: Context, line: str) -> None:
        trace = await ctx.store.get("trace", default=[])
        trace.append(line)
        await ctx.store.set("trace", trace)

    @staticmethod
    def _best(candidates: dict[str, NodeWithScore]) -> list[NodeWithScore]:
        ranked = sorted(candidates.values(), key=lambda n: n.score or 0, reverse=True)
        return ranked[:RERANK_TOP_N]

    async def _stop(self, ctx: Context, answer: str, status: str,
                    sources: list[NodeWithScore] | None = None,
                    rows: list[dict] | None = None) -> StopEvent:
        return StopEvent(result=QAResult(
            answer=answer,
            status=status,
            sources=sources or [],
            queries_tried=await ctx.store.get("queries_tried", default=[]),
            trace=await ctx.store.get("trace", default=[]),
            route=await ctx.store.get("route", default="semantic"),
            sql=await ctx.store.get("sql", default=None),
            rows=rows or [],
        ))

    # ---------------------------------------------------------- 1. validate (no LLM)
    @step
    async def validate_question(self, ctx: Context, ev: StartEvent) -> RouteEvent | StopEvent:
        question = " ".join(str(ev.get("question", "") or "").split())  # trim + collapse spaces

        if len(question) < MIN_QUESTION_CHARS:
            return await self._stop(ctx, "נא לכתוב שאלה 🙂", "invalid_input")
        if len(question) > MAX_QUESTION_CHARS:
            return await self._stop(
                ctx, f"השאלה ארוכה מדי (עד {MAX_QUESTION_CHARS} תווים). נסי לקצר.", "invalid_input"
            )

        # initialise the State for this run
        await ctx.store.set("question", question)
        await ctx.store.set("queries_tried", [])
        await ctx.store.set("candidates", {})      # node_id -> best NodeWithScore seen
        await self._trace(ctx, "validate_question: ok")
        return RouteEvent(question=question)

    # ---------------------------------------------------------- 1b. route (LLM) - Stage C
    @step
    async def route(self, ctx: Context, ev: RouteEvent) -> SearchEvent | StructuredQueryEvent:
        if self.store is None:
            await self._trace(ctx, "route: semantic (no knowledge.json - run extract.py)")
            return SearchEvent(query=ev.question, attempt=1)

        try:
            result = await self.selector.aselect(ROUTES, QueryBundle(ev.question))
            choice, reason = ROUTES[result.ind].name, result.reason
        except Exception as e:   # unparsable selector output: semantic search is the safe default
            choice, reason = "semantic", f"selector failed ({type(e).__name__})"

        await ctx.store.set("route", choice)
        await self._trace(ctx, f"route: {choice} - {reason}")
        if choice == "structured":
            return StructuredQueryEvent(question=ev.question)
        return SearchEvent(query=ev.question, attempt=1)

    # ---------------------------------------------------------- 1c. structured query (LLM -> SQL)
    @step
    async def structured_query(
        self, ctx: Context, ev: StructuredQueryEvent
    ) -> StructuredResultEvent | SearchEvent:
        error = ""
        for attempt in (1, 2):   # a broken query gets one retry, with the error message
            raw = await self.c.llm.apredict(
                TEXT_TO_SQL_PROMPT, schema=SCHEMA_DESCRIPTION, today=date.today().isoformat(),
                question=ev.question, error=error,
            )
            sql = clean_sql(raw)
            try:
                rows = self.store.run(sql)
            except (ValueError, sqlite3.Error) as e:
                await self._trace(ctx, f"structured_query #{attempt}: invalid SQL ({e})")
                error = f"Your previous query failed.\nQuery: {sql}\nError: {e}\nWrite a fixed query.\n"
                continue

            await ctx.store.set("sql", sql)
            await self._trace(ctx, f"structured_query #{attempt}: {len(rows)} rows | {sql}")
            if rows:
                return StructuredResultEvent(sql=sql, rows=rows)
            break   # valid SQL but 0 rows: the data may just be phrased differently

        # validation-based routing: no usable result -> let the semantic search try
        await ctx.store.set("route", "structured->semantic")
        await self._trace(ctx, "structured_query: no result, falling back to semantic search")
        return SearchEvent(query=ev.question, attempt=1)

    # ---------------------------------------------------------- 1d. structured answer (LLM)
    @step
    async def structured_answer(self, ctx: Context, ev: StructuredResultEvent) -> StopEvent:
        answer = await self.c.llm.apredict(
            STRUCTURED_ANSWER_PROMPT,
            question=await ctx.store.get("question"),
            sql=ev.sql, count=len(ev.rows),
            rows=json.dumps(ev.rows, ensure_ascii=False, indent=1),
        )
        await self._trace(ctx, f"structured_answer: {len(ev.rows)} rows")
        return await self._stop(ctx, answer.strip(), "answered", rows=ev.rows)

    # ---------------------------------------------------------- 2. retrieve (no LLM)
    @step
    async def retrieve(self, ctx: Context, ev: SearchEvent) -> RetrievedEvent | NoResultsEvent:
        tried = await ctx.store.get("queries_tried")
        tried.append(ev.query)
        await ctx.store.set("queries_tried", tried)

        nodes = await self.c.retriever.aretrieve(ev.query)
        nodes = [n for n in nodes if (n.score or 0) >= COSINE_CUTOFF]
        await self._trace(ctx, f"retrieve #{ev.attempt}: {len(nodes)} candidates")

        if not nodes:
            return NoResultsEvent(query=ev.query, attempt=ev.attempt)
        return RetrievedEvent(query=ev.query, attempt=ev.attempt, nodes=nodes)

    # ---------------------------------------------------------- 3. rerank (no LLM, a rerank model)
    @step
    async def rerank(self, ctx: Context, ev: RetrievedEvent) -> ContextReadyEvent | LowConfidenceEvent:
        ranked = await asyncio.to_thread(
            self.c.reranker.postprocess_nodes, ev.nodes, query_bundle=QueryBundle(ev.query)
        )
        top_score = ranked[0].score if ranked else 0.0

        # merge into the State: keep the best score each node got in any attempt
        candidates = await ctx.store.get("candidates")
        for n in ranked:
            old = candidates.get(n.node.node_id)
            if old is None or (n.score or 0) > (old.score or 0):
                candidates[n.node.node_id] = n
        await ctx.store.set("candidates", candidates)
        await self._trace(ctx, f"rerank #{ev.attempt}: top score {top_score:.3f}")

        if top_score >= RERANK_CUTOFF:
            return ContextReadyEvent(nodes=self._best(candidates), confidence="high")
        return LowConfidenceEvent(query=ev.query, attempt=ev.attempt, top_score=top_score)

    # ---------------------------------------------------------- 4. rewrite (LLM) - the routing step
    @step
    async def rewrite_query(
        self, ctx: Context, ev: LowConfidenceEvent | NoResultsEvent
    ) -> SearchEvent | ContextReadyEvent | StopEvent:
        candidates = await ctx.store.get("candidates")
        tried = await ctx.store.get("queries_tried")

        if ev.attempt < MAX_SEARCH_ATTEMPTS:
            # apredict goes through Cohere's Chat API (complete() uses the removed Generate API)
            raw = await self.c.llm.apredict(
                REWRITE_PROMPT,
                question=await ctx.store.get("question"),
                tried="\n".join(f"- {q}" for q in tried),
            )
            new_query = raw.strip().strip('"').strip()
            if new_query and new_query not in tried:
                await self._trace(ctx, f"rewrite_query: {new_query!r}")
                return SearchEvent(query=new_query, attempt=ev.attempt + 1)
            await self._trace(ctx, "rewrite_query: no new query")

        # out of attempts: answer with the best we have, or give up
        if candidates:
            await self._trace(ctx, "rewrite_query: giving up, answering with low confidence")
            return ContextReadyEvent(nodes=self._best(candidates), confidence="low")
        await self._trace(ctx, "rewrite_query: nothing found")
        return await self._stop(ctx, "לא מצאתי בתיעוד מידע שקשור לשאלה הזו.", "not_found")

    # ---------------------------------------------------------- 5. synthesize (LLM)
    @step
    async def synthesize(self, ctx: Context, ev: ContextReadyEvent) -> StopEvent:
        question = await ctx.store.get("question")
        response = await self.c.synthesizer.asynthesize(question, nodes=ev.nodes)
        answer = str(response).strip()
        await self._trace(ctx, f"synthesize: {len(ev.nodes)} chunks, confidence={ev.confidence}")

        if not answer or answer == "Empty Response":
            return await self._stop(ctx, "לא הצלחתי לנסח תשובה. נסי לנסח את השאלה אחרת.",
                                    "not_found", ev.nodes)
        status = "answered" if ev.confidence == "high" else "low_confidence"
        return await self._stop(ctx, answer, status, ev.nodes)


# ============================================================== public API
def build_workflow(project_name: str | None = None, timeout: float = 180) -> DocsQAWorkflow:
    """A workflow bound to ONE project: its Pinecone namespace and its knowledge.json."""
    project = get_project(project_name)
    store = None
    if project.knowledge_path.exists():
        store = StructuredStore(project.knowledge_path)
        print(f"[structured] {project.name}: {store.counts}")
    else:
        print(f"[structured] {project.name}: {project.knowledge_path} not found - semantic search only. "
              f"Run: python src/extract.py --project {project.name}")
    return DocsQAWorkflow(components=build_components(project.namespace), store=store,
                          timeout=timeout, verbose=False)


def format_rows_sources(rows: list[dict]) -> str:
    """Unique (tool, file, section) of the rows, in order."""
    seen = []
    for r in rows:
        key = (r.get("tool"), r.get("file"), r.get("section"))
        if r.get("file") and key not in seen:
            seen.append(key)
    return "\n".join(f"- `{t}` · {f}" + (f" › {s}" if s else "") for t, f, s in seen)


def format_result(result: QAResult) -> str:
    """Markdown for the chat UI."""
    if result.rows:   # Stage C: answered from the structured data
        cut = (f"\n\n*⚠️ הוצגו רק {MAX_SQL_ROWS} הפריטים הראשונים*"
               if len(result.rows) >= MAX_SQL_ROWS else "")
        return (f"{result.answer}\n\n**מקורות** (🗂️ נתונים מובנים, {len(result.rows)} פריטים):\n"
                f"{format_rows_sources(result.rows)}{cut}\n\n```sql\n{result.sql}\n```")
    if result.status in ("invalid_input", "not_found") and not result.sources:
        return result.answer
    warning = ""
    if result.status == "low_confidence":
        warning = ("⚠️ *ביטחון נמוך: לא נמצא קטע שעונה ישירות על השאלה. "
                   "התשובה מבוססת על הקטעים הקרובים ביותר.*\n\n")
    searches = f"\n\n*🔍 חיפושים: {len(result.queries_tried)}*" if len(result.queries_tried) > 1 else ""
    if result.route == "structured->semantic":
        searches += "\n\n*🗂️ לא נמצאו פריטים בנתונים המובנים, התשובה מחיפוש בטקסט*"
    return f"{warning}{result.answer}\n\n**מקורות:**\n{format_sources(result.sources)}{searches}"


async def _cli() -> None:
    import sys
    workflow = build_workflow(project_arg(sys.argv))   # python src/query_workflow.py [--project NAME]
    while True:
        q = input("\nשאלה (Enter ריק ליציאה): ").strip()
        if not q:
            break
        result: QAResult = await workflow.run(question=q)
        print(format_result(result))
        print("\n--- trace ---\n" + "\n".join(result.trace))


if __name__ == "__main__":
    asyncio.run(_cli())