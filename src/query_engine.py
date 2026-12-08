"""
שאלה -> Retrieve -> Postprocess -> Synthesize -> תשובה
"""
from llama_index.core import PromptTemplate, VectorStoreIndex, get_response_synthesizer
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.llms.cohere import Cohere
from llama_index.postprocessor.cohere_rerank import CohereRerank
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone

from config import (
    COHERE_API_KEY, EMBED_MODEL, LLM_MODEL, RERANK_MODEL, RERANK_CUTOFF,
    PINECONE_API_KEY, PINECONE_INDEX_NAME, PINECONE_NAMESPACE,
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


def build_query_engine() -> RetrieverQueryEngine:
    pc = Pinecone(api_key=PINECONE_API_KEY)
    vector_store = PineconeVectorStore(
        pinecone_index=pc.Index(PINECONE_INDEX_NAME), namespace=PINECONE_NAMESPACE
    )
    embed_model = CohereEmbedding(api_key=COHERE_API_KEY, model_name=EMBED_MODEL)
    index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)

    # 1. Retrieve
    retriever = VectorIndexRetriever(index=index, similarity_top_k=15)

    # 2. Postprocessing
    postprocessors = [
        # א. סינון גס לפי דמיון וקטורי (cosine)
        SimilarityPostprocessor(similarity_cutoff=0.2),
        # ב. דירוג מחדש מדויק - השאלה וה-chunk נקראים יחד
        CohereRerank(api_key=COHERE_API_KEY, model=RERANK_MODEL, top_n=8),
    ]
    # 3. Synthesizing
    llm = Cohere(api_key=COHERE_API_KEY, model=LLM_MODEL, temperature=0.1)
    synthesizer = get_response_synthesizer(
        llm=llm, response_mode="compact", text_qa_template=QA_PROMPT
    )

    return RetrieverQueryEngine(
        retriever=retriever,
        response_synthesizer=synthesizer,
        node_postprocessors=postprocessors,
    )


def format_sources(response) -> str:
    lines = []
    for n in response.source_nodes:
        m = n.node.metadata
        header = m.get("header_path", "").strip("/")
        title = m.get("doc_title", "")
        score = f"{n.score:.2f}" if n.score is not None else "-"
        lines.append(f"- `{m.get('tool')}` · {m.get('rel_path')}"
                     + (f" ({title})" if title else "")
                     + (f" › {header}" if header else "") + f" (score {score})")
    return "\n".join(lines)


if __name__ == "__main__":
    engine = build_query_engine()
    while True:
        q = input("\nשאלה (Enter ריק ליציאה): ").strip()
        if not q:
            break
        r = engine.query(q)
        print(r.response, "\n\nמקורות:\n" + format_sources(r))