"""Draws both workflows as interactive HTML files (for the submission).
Requires: pip install llama-index-utils-workflow
"""
from pathlib import Path

from llama_index.utils.workflow import draw_all_possible_flows

from ingest_workflow import IngestWorkflow
from query_workflow import DocsQAWorkflow

out = Path(__file__).resolve().parent.parent / "docs"
out.mkdir(exist_ok=True)
draw_all_possible_flows(DocsQAWorkflow(), filename=str(out / "query_workflow.html"))
draw_all_possible_flows(IngestWorkflow(), filename=str(out / "ingest_workflow.html"))
print(f"Saved to {out}")