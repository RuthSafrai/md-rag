"""
Stage B - the ingestion pipeline (prepare.py) as an event-driven Workflow.

    StartEvent(dry_run)
        |
    [load] --no files / all empty--> StopEvent(error)
        | DocumentsLoadedEvent
        v
    [chunk_documents] --no chunks--> StopEvent(error)
        | NodesReadyEvent
        v
    [index] --dry_run--> StopEvent(summary, nothing written)
        |
    StopEvent(summary)

No step here calls an LLM. A workflow step is a unit of work with a clear
input and output, not necessarily an LLM call.
"""
import asyncio

from llama_index.core.schema import BaseNode, Document
from llama_index.core.workflow import Context, Event, StartEvent, StopEvent, Workflow, step

from loader import load_documents
from prepare import build_index, chunk, get_vector_store

MIN_CHUNK_CHARS = 20   # shorter chunks are only a heading or a stray line: no value as search results


class DocumentsLoadedEvent(Event):
    documents: list[Document]


class NodesReadyEvent(Event):
    nodes: list[BaseNode]


class IngestWorkflow(Workflow):

    @step
    async def load(self, ctx: Context, ev: StartEvent) -> DocumentsLoadedEvent | StopEvent:
        await ctx.store.set("dry_run", bool(ev.get("dry_run", False)))

        documents = await asyncio.to_thread(load_documents)
        if not documents:
            return StopEvent(result="❌ No md files found. Check PROJECT_PATH in .env")

        # validation: an empty file creates empty chunks and wastes embeddings
        non_empty = [d for d in documents if d.text.strip()]
        skipped = [d.metadata["rel_path"] for d in documents if not d.text.strip()]
        if skipped:
            print(f"[load] skipping empty files: {skipped}")
        if not non_empty:
            return StopEvent(result="❌ All md files are empty")

        await ctx.store.set("documents_count", len(non_empty))
        return DocumentsLoadedEvent(documents=non_empty)

    @step
    async def chunk_documents(self, ctx: Context, ev: DocumentsLoadedEvent) -> NodesReadyEvent | StopEvent:
        nodes = await asyncio.to_thread(chunk, ev.documents)

        # validation: drop chunks that have (almost) no text
        kept = [n for n in nodes if len(n.get_content().strip()) >= MIN_CHUNK_CHARS]
        print(f"[chunk] {len(nodes)} chunks, dropped {len(nodes) - len(kept)} tiny ones")
        if not kept:
            return StopEvent(result="❌ Chunking produced no usable chunks")

        await ctx.store.set("chunks_count", len(kept))
        return NodesReadyEvent(nodes=kept)

    @step
    async def index(self, ctx: Context, ev: NodesReadyEvent) -> StopEvent:
        docs = await ctx.store.get("documents_count")
        summary = f"{docs} documents -> {len(ev.nodes)} chunks"

        if await ctx.store.get("dry_run"):
            return StopEvent(result=f"🧪 Dry run: {summary} (nothing was written to Pinecone)")

        def _write() -> None:
            build_index(ev.nodes, get_vector_store())

        await asyncio.to_thread(_write)
        return StopEvent(result=f"✅ Indexed {summary}")


async def main(dry_run: bool = False) -> None:
    # timeout=None: embedding many chunks can take minutes
    result = await IngestWorkflow(timeout=None).run(dry_run=dry_run)
    print(result)


if __name__ == "__main__":
    import sys
    asyncio.run(main(dry_run="--dry-run" in sys.argv))