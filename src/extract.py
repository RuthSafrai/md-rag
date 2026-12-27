"""
Stage C - Structured Data Extraction: md files -> data/knowledge.json

For every md file, the LLM fills in a FileExtraction (schema.py): LLMTextCompletionProgram
puts the Pydantic JSON schema in the prompt and validates the JSON the LLM returns.
Each item gets an id, its source (tool, file, section) and observed_at (the date
written next to it, or else the file's last-modified date).

Incremental: a file whose sha256 did not change keeps its items from the previous run,
so re-running costs LLM calls only for files that changed.

    python src/extract.py                    # extract (only changed files), first project
    python src/extract.py --project NAME     # a specific project from projects.json
    python src/extract.py --full             # re-extract everything
"""
import hashlib
import json
import sys
import time
from datetime import datetime, timezone

from llama_index.core import PromptTemplate
from llama_index.core.program import LLMTextCompletionProgram
from llama_index.llms.cohere import Cohere

from config import COHERE_API_KEY, LLM_MODEL
from loader import load_documents
from projects import get_project, project_arg
from schema import ITEM_TYPES, SCHEMA_VERSION, TAGS, FileExtraction

EXTRACT_PROMPT = PromptTemplate(
    "You extract structured knowledge from a documentation file of a software project.\n"
    "The file was written by the AI coding tool '{tool}'. Path: {rel_path}\n"
    "---------------------\n"
    "{text}\n"
    "---------------------\n"
    "Extract:\n"
    "- decisions: choices that were made (often with a reason, or 'X instead of Y').\n"
    "- rules: guidelines and constraints that work must follow (must / always / never).\n"
    "- warnings: sensitive areas, things not to change without checking, known risks.\n"
    "Guidelines:\n"
    "- Only what the text states. Do not invent items. Empty lists are fine.\n"
    "- One item per idea. Do not split one rule into many tiny items, and do not copy "
    "plain descriptions of how the code works.\n"
    "- Write all text fields in English, even if the file is in Hebrew.\n"
    "- section = the nearest markdown heading above the item.\n"
    "- decided_on only if a date is written for that decision (format YYYY-MM-DD).\n"
    "- tags: 1-3 tags, only from this list: {tags}\n"
)


def sha256(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_program(llm: Cohere) -> LLMTextCompletionProgram:
    # Not llm.structured_predict(): it uses function calling, and Cohere's v1 tool calls
    # cannot describe nested objects (a list of Decision), so the lists came back as strings.
    return LLMTextCompletionProgram.from_defaults(
        output_cls=FileExtraction, prompt=EXTRACT_PROMPT, llm=llm)


def extract_file(program: LLMTextCompletionProgram, doc) -> FileExtraction:
    """One LLM call per file. Waits and retries on a rate limit (trial keys: ~20 calls/min)."""
    for attempt in range(3):
        try:
            return program(
                tool=doc.metadata["tool"], rel_path=doc.metadata["rel_path"],
                text=doc.text, tags=", ".join(TAGS),
            )
        except Exception as e:
            if attempt == 2 or "429" not in str(e):
                raise
            print("   rate limit, waiting 60s ...")
            time.sleep(60)


def to_records(extraction: FileExtraction, doc) -> dict[str, list[dict]]:
    """Add source + observed_at to every item, and drop tags outside the vocabulary."""
    m = doc.metadata
    file_date = datetime.fromisoformat(m["last_modified"]).astimezone().date().isoformat()  # local date
    records = {}
    for key in ITEM_TYPES:
        records[key] = []
        for item in getattr(extraction, key):
            r = item.model_dump()
            r["tags"] = [t for t in r["tags"] if t in TAGS]
            r["source"] = {"tool": m["tool"], "file": m["rel_path"], "anchor": r.pop("section")}
            # a date written in the text beats the file date (all files may be saved the same day)
            r["observed_at"] = r.get("decided_on") or file_date
            records[key].append(r)
    return records


def load_previous(path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def main(project_name: str | None = None, full: bool = False) -> None:
    project = get_project(project_name)
    knowledge_path = project.knowledge_path
    print(f"project: {project.name} -> {knowledge_path}")

    documents = [d for d in load_documents(project.path) if d.text.strip()]
    if not documents:
        sys.exit(f"❌ No md files found in project {project.name!r}: {project.path}")

    previous = {} if full else load_previous(knowledge_path)
    prev_hashes = {f["path"]: f["hash"] for s in previous.get("sources", []) for f in s["files"]}
    prev_items = previous.get("items", {})

    program = build_program(Cohere(api_key=COHERE_API_KEY, model=LLM_MODEL, temperature=0))
    items = {key: [] for key in ITEM_TYPES}
    sources: dict[str, list[dict]] = {}

    for doc in documents:
        m = doc.metadata
        digest = sha256(doc.text)
        sources.setdefault(m["tool"], []).append(
            {"path": m["rel_path"], "last_modified": m["last_modified"], "hash": digest})

        if prev_hashes.get(m["rel_path"]) == digest:
            for key in ITEM_TYPES:   # unchanged file: reuse its items, no LLM call
                items[key] += [i for i in prev_items.get(key, []) if i["source"]["file"] == m["rel_path"]]
            print(f"= {m['rel_path']} (unchanged)")
            continue

        records = to_records(extract_file(program, doc), doc)
        for key in ITEM_TYPES:
            items[key] += records[key]
        print(f"+ {m['rel_path']}: " + ", ".join(f"{len(v)} {k}" for k, v in records.items()))

    # ids are numbered after all files are processed: dec-001, rule-001, warn-001 ...
    for key, prefix in ITEM_TYPES.items():
        for n, item in enumerate(items[key], start=1):
            item["id"] = f"{prefix}-{n:03d}"

    knowledge = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": [{"tool": t, "files": f} for t, f in sources.items()],
        "items": items,
    }
    knowledge_path.parent.mkdir(parents=True, exist_ok=True)
    knowledge_path.write_text(json.dumps(knowledge, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ {knowledge_path}: " + ", ".join(f"{len(v)} {k}" for k, v in items.items()))


if __name__ == "__main__":
    main(project_name=project_arg(sys.argv), full="--full" in sys.argv)