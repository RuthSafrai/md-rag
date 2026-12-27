"""
שלב 1 - Loading.
מוצאים את כל קבצי ה-md של כל כלי, וטוענים אותם ל-Document
יחד עם metadata: איזה כלי, איזה קובץ, איזה סוג מסמך ומתי שונה.
"""
from datetime import datetime, timezone
from pathlib import Path

from llama_index.core import SimpleDirectoryReader
from llama_index.readers.file import FlatReader

from config import EXCLUDED_DIRS, existing_sources


def find_md_files(root: Path, patterns: list[str]) -> list[Path]:
    """מחזיר את כל הקבצים שמתאימים לתבניות, בלי כפילויות ובלי תיקיות מוחרגות."""
    found: set[Path] = set()
    for pattern in patterns:
        for path in root.glob(pattern):
            if path.is_file() and not (set(path.relative_to(root).parts) & EXCLUDED_DIRS):
                found.add(path.resolve())
    return sorted(found)


def detect_doc_type(tool: str, rel_path: str) -> str:
    """מסווג את הקובץ לפי המיקום שלו."""
    p = rel_path.replace("\\", "/").lower()
    if tool == "kiro":
        if "/steering/" in p:
            return "steering"
        if "/specs/" in p:
            return f"spec-{Path(p).stem}"
        if p.startswith("docs/"):
            return "docs"            # תיעוד כללי שהכלי כתב
        if p == "readme.md":
            return "readme"
        return "kiro-other"
    if tool == "claude_code":
        if p.endswith("claude.md"):
            return "memory"
        for kind in ("commands", "agents", "skills", "plans"):
            if f"/{kind}/" in f"/{p}":
                return kind
        return "claude-other"
    if tool == "shared":
        if p == "readme.md":
            return "readme"
        if p.startswith("docs/"):
            return "docs"
        return "shared-other"
    return "other"

def extract_title(text: str, fallback: str) -> str:
    """הכותרת הראשית של הקובץ = שורת ה-'# ' הראשונה. אם אין - שם הקובץ."""
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback

def load_documents(root: str | None = None):
    """Loads the md files of one project folder. root=None -> the first configured project."""
    if root is None:
        from projects import get_project   # imported here: projects.py imports config, not loader
        root = get_project().path
    documents = []
    for src in existing_sources(root):
        tool, root = src["tool"], Path(src["root"]).resolve()
        files = find_md_files(root, src["patterns"])
        print(f"[{tool}] נמצאו {len(files)} קבצי md")
        if not files:
            continue

        def file_metadata(file_path: str, tool=tool, root=root) -> dict:
            path = Path(file_path)
            rel = path.relative_to(root).as_posix()
            mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
            return {
                "tool": tool,
                "file_name": path.name,
                "rel_path": rel,
                "file_path": str(path),
                "doc_type": detect_doc_type(tool, rel),
                "last_modified": mtime.isoformat(),
            }

        reader = SimpleDirectoryReader(
            input_files=[str(f) for f in files],
            file_extractor={".md": FlatReader()},
            file_metadata=file_metadata,
        )
        docs = reader.load_data()

        for doc in docs:
            doc.id_ = f"{tool}:{doc.metadata['rel_path']}"
            doc.metadata["doc_title"] = extract_title(doc.text, Path(doc.metadata["rel_path"]).stem)
            noise = ["file_path", "file_name", "filename", "extension"]
            doc.excluded_embed_metadata_keys = noise + ["last_modified"]
            doc.excluded_llm_metadata_keys = noise
        documents.extend(docs)

    return documents


if __name__ == "__main__":
    import sys
    from projects import get_project, project_arg
    project = get_project(project_arg(sys.argv))
    print(f"project: {project.name} ({project.path})")
    for d in load_documents(project.path):
        print(f"{d.metadata['tool']:12} {d.metadata['doc_type']:15} {d.metadata['rel_path']}")