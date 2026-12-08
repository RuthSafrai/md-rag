"""
הגדרות מרכזיות: מפתחות, שמות מודלים, ואיפה כל כלי שומר את קבצי ה-md שלו.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# # נטפרי: פותר בעיות SSL. אם הספרייה לא מותקנת - מדלגים.
# try:
#     from netfree_unstrict_ssl import unstrict_ssl
#     unstrict_ssl()
# except ImportError:
#     pass

COHERE_API_KEY = os.environ["COHERE_API_KEY"]
PINECONE_API_KEY = os.environ["PINECONE_API_KEY"]

PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "md-rag")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "agent-docs")

EMBED_MODEL = os.getenv("EMBED_MODEL", "embed-multilingual-v3.0")
EMBED_DIM = 1024
RERANK_MODEL = os.getenv("RERANK_MODEL", "rerank-multilingual-v3.0")
LLM_MODEL = os.getenv("LLM_MODEL", "command-a-03-2025")
RERANK_CUTOFF = float(os.getenv("RERANK_CUTOFF", "0.1"))
PROJECT_PATH = os.getenv("PROJECT_PATH")

# --- Stage B: retrieval & validation settings used by the workflows ---
SIMILARITY_TOP_K = 15          # how many candidates the vector search returns
COSINE_CUTOFF = 0.2            # drop candidates below this cosine similarity
RERANK_TOP_N = 8               # how many chunks survive the rerank
MAX_SEARCH_ATTEMPTS = int(os.getenv("MAX_SEARCH_ATTEMPTS", "2"))  # 1 = no retry
MIN_QUESTION_CHARS = 3
MAX_QUESTION_CHARS = 1000

SOURCES = [
    {
        "tool": "claude_code",
        "root": PROJECT_PATH,
        "patterns": [
            "**/CLAUDE.md",          # כולל גם את CLAUDE.md שבשורש
            ".claude/**/*.md",       # commands / agents / skills / plans
        ],
    },
    {
        "tool": "kiro",
        "root": PROJECT_PATH,
        "patterns": [
            ".kiro/**/*.md",         # steering + specs
        ],
    },
    {
        "tool": "shared",            # קבצים של הפרויקט עצמו, לא של כלי מסוים
        "root": PROJECT_PATH,
        "patterns": [
            "README.md",
            "docs/**/*.md",
        ],
    },
]
EXCLUDED_DIRS = {"node_modules", ".git", ".venv", "venv", "dist", "build", "__pycache__"}


def existing_sources():
    """מחזיר רק מקורות שהוגדר להם נתיב שקיים בפועל."""
    result = []
    for src in SOURCES:
        root = src["root"]
        if root and Path(root).is_dir():
            result.append(src)
        else:
            print(f"[אזהרה] לכלי {src['tool']} לא הוגדר נתיב תקין: {root!r} - מדלגת")
    return result

# --- Stage C: structured knowledge layer ---
KNOWLEDGE_PATH = Path(__file__).resolve().parent.parent / "data" / "knowledge.json"
MAX_SQL_ROWS = 100             # cap on rows a structured query may return