"""
Multi-project support: which projects the chat can work on, and where each one's data lives.

projects.json (repo root, git-ignored, because the paths are local to this machine):

    {
      "memory-card-game": "C:/code/memory-card-game",
      "todo-app": "D:/projects/todo-app"
    }

Every project gets its own data, so answers never mix projects:
    - Pinecone namespace:  <PINECONE_NAMESPACE>-<name>   e.g. agent-docs-todo-app
    - structured data:     data/<name>/knowledge.json

Without projects.json, the single PROJECT_PATH from .env is used as the project "default",
with the original namespace and data/knowledge.json, so existing setups keep working unchanged.
A project named "default" inside projects.json keeps that original data too, so creating the
file (by hand or from the chat's "add project" panel) does not force a re-index.
"""
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from config import KNOWLEDGE_PATH, PINECONE_NAMESPACE, PROJECT_PATH

ROOT = Path(__file__).resolve().parent.parent
PROJECTS_FILE = ROOT / "projects.json"
DATA_DIR = ROOT / "data"
DEFAULT_NAME = "default"
_VALID_NAME = re.compile(r"^[A-Za-z0-9_-]{1,40}$")   # used in a namespace and a folder name


@dataclass(frozen=True)
class Project:
    name: str
    path: str               # the folder that contains .claude/, .kiro/, CLAUDE.md ...
    namespace: str          # Pinecone namespace of its vectors
    knowledge_path: Path    # its structured data (Stage C)


def _read_projects_file() -> dict[str, str]:
    try:
        data = json.loads(PROJECTS_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        sys.exit(f"❌ {PROJECTS_FILE.name} is not valid JSON: {e}")
    if not isinstance(data, dict) or not all(isinstance(v, str) for v in data.values()):
        sys.exit(f'❌ {PROJECTS_FILE.name} must look like {{"name": "path", ...}}')
    return data


def load_projects() -> dict[str, Project]:
    """All usable projects, in file order. Invalid names and missing folders are skipped with a warning."""
    if not PROJECTS_FILE.exists():
        if PROJECT_PATH and Path(PROJECT_PATH).is_dir():
            return {DEFAULT_NAME: Project(DEFAULT_NAME, PROJECT_PATH, PINECONE_NAMESPACE, KNOWLEDGE_PATH)}
        return {}

    projects = {}
    for name, path in _read_projects_file().items():
        if not _VALID_NAME.match(name):
            print(f"[projects] skipping {name!r}: use only letters, digits, '-' and '_'")
            continue
        if not Path(path).is_dir():
            print(f"[projects] skipping {name!r}: folder not found: {path}")
            continue
        projects[name] = _make_project(name, path)
    return projects


def _make_project(name: str, path: str) -> Project:
    if name == DEFAULT_NAME:   # the original single-project data: namespace and file stay the same
        return Project(name, path, PINECONE_NAMESPACE, KNOWLEDGE_PATH)
    return Project(
        name=name,
        path=path,
        namespace=f"{PINECONE_NAMESPACE}-{name}",
        knowledge_path=DATA_DIR / name / "knowledge.json",
    )


# ============================================================== adding projects (used by the chat UI)
def clean_path(raw: str) -> str:
    """A pasted path: trims spaces and the quotes that Windows 'Copy as path' adds."""
    return raw.strip().strip('"').strip("'").strip()


def check_new_project(name: str, path: str) -> list[str]:
    """Problems that block adding this project (an empty list means it can be added)."""
    errors = []
    if not _VALID_NAME.match(name):
        errors.append("השם יכול להכיל רק אותיות באנגלית, ספרות, '-' ו-'_' (עד 40 תווים).")
    elif name in load_projects():
        errors.append(f"כבר יש פרויקט בשם {name}.")
    if not path:
        errors.append("חסר נתיב לתיקיית הפרויקט.")
    elif not Path(path).is_dir():
        errors.append("התיקייה לא נמצאה במחשב הזה.")
    return errors


def _write_projects_file(data: dict[str, str]) -> None:
    PROJECTS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_project(name: str, path: str) -> Project:
    """Adds a project to projects.json. The first time, the file is created with the current
    single project as "default", so it stays in the list with its existing data."""
    if PROJECTS_FILE.exists():
        data = _read_projects_file()
    else:
        data = {DEFAULT_NAME: PROJECT_PATH} if PROJECT_PATH and Path(PROJECT_PATH).is_dir() else {}
    data[name] = str(Path(path).resolve())
    _write_projects_file(data)
    return _make_project(name, data[name])


def remove_project(name: str) -> None:
    """Removes a project from projects.json only. Its Pinecone vectors and knowledge.json are kept."""
    if PROJECTS_FILE.exists():
        data = _read_projects_file()
        if data.pop(name, None) is not None:
            _write_projects_file(data)


def get_project(name: str | None = None) -> Project:
    """The project with this name, or the first one when name is None."""
    projects = load_projects()
    if not projects:
        sys.exit("❌ No project configured. Create projects.json (see projects.example.json) "
                 "or set PROJECT_PATH in .env")
    if name is None:
        return next(iter(projects.values()))
    if name not in projects:
        sys.exit(f"❌ Unknown project {name!r}. Available: {', '.join(projects)}")
    return projects[name]


def project_arg(argv: list[str]) -> str | None:
    """Reads '--project NAME' from the command line (None = the first project)."""
    if "--project" in argv:
        i = argv.index("--project")
        if i + 1 < len(argv):
            return argv[i + 1]
        sys.exit("❌ --project needs a name")
    return None


if __name__ == "__main__":
    for p in load_projects().values():
        has_data = "yes" if p.knowledge_path.exists() else "missing (run extract.py --project NAME)"
        print(f"{p.name:20} {p.path}\n{'':20} namespace={p.namespace}  knowledge={has_data}")
