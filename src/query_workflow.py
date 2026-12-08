"""
Stage B - the query pipeline as an event-driven Workflow.

    StartEvent(question)
        |
    [validate_question] --invalid--> StopEvent (message to the user)
        | SearchEvent(query, attempt=1)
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
from dataclasses import dataclass, field

from llama_index.core import PromptTemplate
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core.workflow import Context, Event, StartEvent, StopEvent, Workflow, step

from config import (
    COSINE_CUTOFF, MAX_QUESTION_CHARS, MAX_SEARCH_ATTEMPTS, MIN_QUESTION_CHARS,
    RERANK_CUTOFF, RERANK_TOP_N,
)
from query_engine import QueryComponents, build_components, format_sources


# ============================================================== Events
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


# ============================================================== Workflow
class DocsQAWorkflow(Workflow):
    def __init__(self, components: QueryComponents | None = None, **kwargs):
        # components=None is allowed so the workflow can be drawn without API keys
        super().__init__(**kwargs)
        self.c = components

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
                    sources: list[NodeWithScore] | None = None) -> StopEvent:
        return StopEvent(result=QAResult(
            answer=answer,
            status=status,
            sources=sources or [],
            queries_tried=await ctx.store.get("queries_tried", default=[]),
            trace=await ctx.store.get("trace", default=[]),
        ))

    # ---------------------------------------------------------- 1. validate (no LLM)
    @step
    async def validate_question(self, ctx: Context, ev: StartEvent) -> SearchEvent | StopEvent:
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
        return SearchEvent(query=question, attempt=1)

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
def build_workflow(timeout: float = 120) -> DocsQAWorkflow:
    return DocsQAWorkflow(components=build_components(), timeout=timeout, verbose=False)


def format_result(result: QAResult) -> str:
    """Markdown for the chat UI."""
    if result.status in ("invalid_input", "not_found") and not result.sources:
        return result.answer
    warning = ""
    if result.status == "low_confidence":
        warning = ("⚠️ *ביטחון נמוך: לא נמצא קטע שעונה ישירות על השאלה. "
                   "התשובה מבוססת על הקטעים הקרובים ביותר.*\n\n")
    searches = f"\n\n*🔍 חיפושים: {len(result.queries_tried)}*" if len(result.queries_tried) > 1 else ""
    return f"{warning}{result.answer}\n\n**מקורות:**\n{format_sources(result.sources)}{searches}"


async def _cli() -> None:
    workflow = build_workflow()
    while True:
        q = input("\nשאלה (Enter ריק ליציאה): ").strip()
        if not q:
            break
        result: QAResult = await workflow.run(question=q)
        print(format_result(result))
        print("\n--- trace ---\n" + "\n".join(result.trace))


if __name__ == "__main__":
    asyncio.run(_cli())