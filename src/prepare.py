"""
הכנת הנתונים:  Loading -> Chunking -> Embedding -> VectorStoreIndex -> Pinecone
"""
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from config import (
    COHERE_API_KEY, EMBED_DIM, EMBED_MODEL,
    PINECONE_API_KEY, PINECONE_INDEX_NAME, PINECONE_NAMESPACE,
)
from loader import load_documents


def chunk(documents):
    md_parser = MarkdownNodeParser()
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    section_nodes = md_parser.get_nodes_from_documents(documents, show_progress=True)
    nodes = splitter.get_nodes_from_documents(section_nodes, show_progress=True)
    print(f"{len(section_nodes)} סעיפים -> {len(nodes)} chunks")
    return nodes


def get_vector_store():
    pc = Pinecone(api_key=PINECONE_API_KEY)
    if PINECONE_INDEX_NAME not in pc.list_indexes().names():
        print(f"יוצרת אינדקס חדש ב-Pinecone: {PINECONE_INDEX_NAME}")
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    pinecone_index = pc.Index(PINECONE_INDEX_NAME)

    if PINECONE_NAMESPACE in pinecone_index.describe_index_stats().namespaces:
        pinecone_index.delete(delete_all=True, namespace=PINECONE_NAMESPACE)
        print("ה-namespace הקודם נוקה")

    return PineconeVectorStore(pinecone_index=pinecone_index, namespace=PINECONE_NAMESPACE)


def build_index(nodes, vector_store):
    embed_model = CohereEmbedding(api_key=COHERE_API_KEY, model_name=EMBED_MODEL)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    return VectorStoreIndex(
        nodes=nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )


def main():
    documents = load_documents()
    print(f"נטענו {len(documents)} מסמכים")
    if not documents:
        raise SystemExit("לא נמצאו קבצים. בדקי את PROJECT_PATH בקובץ .env")

    nodes = chunk(documents)
    vector_store = get_vector_store()
    build_index(nodes, vector_store)
    print("✅ האינדוקס הסתיים")


if __name__ == "__main__":
    main()