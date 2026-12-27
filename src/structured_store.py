"""
Stage C - the query layer over data/knowledge.json.

knowledge.json is the source of truth: easy to read, diff and commit.
At startup it is loaded into an in-memory SQLite database, so the LLM can write plain
SQL against it (filter, sort by date, count, list everything), and we can check that
SQL before running it.
"""
import json
import re
import sqlite3
from pathlib import Path

from config import KNOWLEDGE_PATH, MAX_SQL_ROWS
from schema import TAGS

# table -> columns. source.{tool,file,anchor} are flattened into tool, file, section.
TABLES = {
    "decisions": ["id", "title", "summary", "reason", "status", "decided_on",
                  "tags", "tool", "file", "section", "observed_at"],
    "rules": ["id", "rule", "scope", "notes", "tags", "tool", "file", "section", "observed_at"],
    "warnings": ["id", "area", "message", "severity", "tags", "tool", "file", "section", "observed_at"],
}

# What the LLM sees when it writes SQL. The column notes matter as much as the names.
SCHEMA_DESCRIPTION = """SQLite tables (all text fields are in ENGLISH):

decisions(id, title, summary, reason, status, decided_on, tags, tool, file, section, observed_at)
  - choices made in the project. status: 'active' | 'superseded'
  - decided_on: 'YYYY-MM-DD' if the docs give a date, else NULL
rules(id, rule, scope, notes, tags, tool, file, section, observed_at)
  - guidelines and constraints (must / always / never). scope: ui, code, i18n, rtl, storage ...
warnings(id, area, message, severity, tags, tool, file, section, observed_at)
  - sensitive areas / do-not-touch. severity: 'high' | 'medium' | 'low'

Common columns:
  - tags: comma-wrapped list, e.g. ',ui,rtl,'  -> filter with  tags LIKE '%,rtl,%'
    allowed tags: {tags}
  - tool: 'claude_code' | 'kiro' | 'shared'
  - file: path of the md file; section: the heading inside it
  - observed_at: 'YYYY-MM-DD', the date of the item (written date, else file date)
""".replace("{tags}", ", ".join(TAGS))

_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum)\b", re.I)


def clean_sql(raw: str) -> str:
    """LLMs like to wrap SQL in ```sql fences and end it with ';'."""
    sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", raw.strip(), flags=re.I).strip()
    return sql.rstrip(";").strip()


def validate_sql(sql: str) -> None:
    """Only a single read-only SELECT may run. Raises ValueError otherwise."""
    if not sql:
        raise ValueError("empty query")
    if not re.match(r"^(select|with)\b", sql, re.I):
        raise ValueError("only SELECT queries are allowed")
    if ";" in sql:
        raise ValueError("only one statement is allowed")
    if _FORBIDDEN.search(sql):
        raise ValueError("the query must not change data")


class StructuredStore:
    def __init__(self, path: Path = KNOWLEDGE_PATH):
        data = json.loads(path.read_text(encoding="utf-8"))
        self.generated_at: str = data["generated_at"]
        # check_same_thread=False: built at startup, queried from Gradio's worker threads
        self.db = sqlite3.connect(":memory:", check_same_thread=False)

        for table, cols in TABLES.items():
            self.db.execute(f"CREATE TABLE {table} ({', '.join(cols)})")
            insert = f"INSERT INTO {table} VALUES ({', '.join('?' * len(cols))})"
            for item in data["items"].get(table, []):
                row = {
                    **item,
                    "tool": item["source"]["tool"],
                    "file": item["source"]["file"],
                    "section": item["source"]["anchor"],
                    "tags": "," + ",".join(item["tags"]) + ",",
                }
                self.db.execute(insert, [row.get(c) for c in cols])
        self.db.commit()
        self.db.execute("PRAGMA query_only = ON")   # second safety net, after validate_sql

        self.counts = {t: self.db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in TABLES}

    def run(self, sql: str) -> list[dict]:
        """Validate, run, and return up to MAX_SQL_ROWS rows as dicts."""
        validate_sql(sql)
        cursor = self.db.execute(sql)
        columns = [c[0] for c in cursor.description]
        return [dict(zip(columns, r)) for r in cursor.fetchmany(MAX_SQL_ROWS)]


if __name__ == "__main__":
    import sys
    from projects import get_project, project_arg
    project = get_project(project_arg(sys.argv))
    store = StructuredStore(project.knowledge_path)
    print(f"[{project.name}] {project.knowledge_path} ({store.generated_at}): {store.counts}")
    while True:
        sql = input("\nSQL (Enter ריק ליציאה): ").strip()
        if not sql:
            break
        try:
            for row in store.run(clean_sql(sql)):
                print(row)
        except (ValueError, sqlite3.Error) as e:
            print(f"❌ {e}")