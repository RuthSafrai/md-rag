"""
The building blocks of the query side: retriever, reranker, LLM, synthesizer.

- Stage A uses them as a linear pipeline (build_query_engine).
- Stage B uses the same blocks, but each one runs inside its own Workflow step
  (see query_workflow.py), so the flow can branch and retry.
"""
from dataclasses import dataclass

from llama_index.core import PromptTemplate, VectorStoreIndex, get_response_synthesizer
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import BaseSynthesizer
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.schema import NodeWithScore
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.llms.cohere import Cohere
from llama_index.postprocessor.cohere_rerank import CohereRerank
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone

from config import (
    COHERE_API_KEY, COSINE_CUTOFF, EMBED_MODEL, LLM_MODEL, RERANK_MODEL, RERANK_TOP_N,
    PINECONE_API_KEY, PINECONE_INDEX_NAME, PINECONE_NAMESPACE, SIMILARITY_TOP_K,
)

QA_PROMPT = PromptTemplate(
    "You answer questions about a software project, based ONLY on documentation files "
    "that AI coding tools (Claude Code, Kiro) keep for that project, plus shared project docs (tool = shared).\n"
    "Each excerpt below starts with metadata: tool, rel_path, doc_type, doc_title, header_path.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Rules:\n"
    "- Always answer in the language of the question (Hebrew question -> Hebrew answer).\n"
    "- Use only the excerpts. If they don't contain the answer, say so clearly.\n"
    "- If tools/files contradict each other, point out the contradiction.\n"
    "- Mention which tool and file each fact came from.\n"
    "Question: {query_str}\n"
    "Answer: "
)


@dataclass
class QueryComponents:
    """Everything the query side needs, created once and shared by all requests."""
    retriever: VectorIndexRetriever
    reranker: CohereRerank
    llm: Cohere
    synthesizer: BaseSynthesizer


def build_components(namespace: str = PINECONE_NAMESPACE) -> QueryComponents:
    """The query blocks for one project: the retriever searches only that project's namespace."""
    pc = Pinecone(api_key=PINECONE_API_KEY)
    vector_store = PineconeVectorStore(
        pinecone_index=pc.Index(PINECONE_INDEX_NAME), namespace=namespace
    )
    embed_model = CohereEmbedding(api_key=COHERE_API_KEY, model_name=EMBED_MODEL)
    index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)

    llm = Cohere(api_key=COHERE_API_KEY, model=LLM_MODEL, temperature=0.1)
    return QueryComponents(
        retriever=VectorIndexRetriever(index=index, similarity_top_k=SIMILARITY_TOP_K),
        reranker=CohereRerank(api_key=COHERE_API_KEY, model=RERANK_MODEL, top_n=RERANK_TOP_N),
        llm=llm,
        synthesizer=get_response_synthesizer(
            llm=llm, response_mode="compact", text_qa_template=QA_PROMPT
        ),
    )


def build_query_engine(namespace: str = PINECONE_NAMESPACE) -> RetrieverQueryEngine:
    """Stage A: the same blocks as one linear pipeline (kept for comparison)."""
    c = build_components(namespace)
    return RetrieverQueryEngine(
        retriever=c.retriever,
        response_synthesizer=c.synthesizer,
        node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=COSINE_CUTOFF), c.reranker],
    )


def format_sources(nodes: list[NodeWithScore]) -> str:
    lines = []
    for n in nodes:
        m = n.node.metadata
        header = m.get("header_path", "").strip("/")
        title = m.get("doc_title", "")
        score = f"{n.score:.2f}" if n.score is not None else "-"
        lines.append(f"- `{m.get('tool')}` · {m.get('rel_path')}"
                     + (f" ({title})" if title else "")
                     + (f" › {header}" if header else "") + f" (score {score})")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    from projects import get_project, project_arg
    engine = build_query_engine(get_project(project_arg(sys.argv)).namespace)
    while True:
        q = input("\nשאלה (Enter ריק ליציאה): ").strip()
        if not q:
            break
        r = engine.query(q)
        print(r.response, "\n\nמקורות:\n" + format_sources(r.source_nodes))