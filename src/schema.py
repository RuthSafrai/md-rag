"""
Stage C - the schema of the structured knowledge layer.

Two layers:
1. Extraction models (Decision / Rule / WarningItem): what the LLM fills in for ONE md file.
   The Pydantic models are the "form" the LLM must fill: their fields, types and
   descriptions become the JSON schema that is put in the extraction prompt.
2. The stored file (data/knowledge.json): every item plus where it came from
   (tool, file, section) and when (observed_at), so it can be filtered and sorted.
"""
import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

SCHEMA_VERSION = "1.0"

# A fixed tag vocabulary. Free-text tags would drift ("rtl", "RTL", "right-to-left"),
# and then a structured query like  tags LIKE '%,rtl,%'  would silently miss items.
TAGS = [
    "architecture", "state", "game-logic", "ui", "design", "rtl", "i18n",
    "accessibility", "mobile", "performance", "storage", "build", "release",
    "testing", "docs", "difficulty", "history", "leaderboard",
]


class Decision(BaseModel):
    """A choice that was made in the project, usually between alternatives."""
    title: str = Field(description="Short name of the decision, in English")
    summary: str = Field(description="What was decided, one sentence, in English")
    reason: str | None = Field(default=None, description="Why, if the text says so, in English")
    status: Literal["active", "superseded"] = Field(
        default="active", description="'superseded' if the text says it was replaced or cancelled")
    decided_on: str | None = Field(
        default=None, description="YYYY-MM-DD, ONLY if the text states a date for this decision")
    tags: list[str] = Field(default_factory=list, description=f"1-3 tags from: {', '.join(TAGS)}")
    section: str = Field(description="The markdown heading the decision appears under")

    @field_validator("decided_on", mode="before")
    @classmethod
    def only_real_dates(cls, v):
        # the LLM sometimes writes partial dates like "2025-01-XX": a wrong date is worse than none
        return v if isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v) else None


class Rule(BaseModel):
    """A guideline or constraint that code or work must follow ("must", "always", "never")."""
    rule: str = Field(description="The rule itself, one sentence, in English")
    scope: str = Field(description="Where it applies, one word: ui, code, i18n, rtl, storage, process ...")
    notes: str | None = Field(default=None, description="Exceptions or details, in English")
    tags: list[str] = Field(default_factory=list, description=f"1-3 tags from: {', '.join(TAGS)}")
    section: str = Field(description="The markdown heading the rule appears under")


class WarningItem(BaseModel):
    """Something sensitive: code or an area that must not be changed without care."""
    area: str = Field(description="The file, function, component or topic at risk")
    message: str = Field(description="What must be avoided or checked, one sentence, in English")
    severity: Literal["high", "medium", "low"] = Field(
        description="high = explicitly marked sensitive / do not touch")
    tags: list[str] = Field(default_factory=list, description=f"1-3 tags from: {', '.join(TAGS)}")
    section: str = Field(description="The markdown heading the warning appears under")


class FileExtraction(BaseModel):
    """Everything extracted from one md file."""
    decisions: list[Decision] = Field(default_factory=list)
    rules: list[Rule] = Field(default_factory=list)
    warnings: list[WarningItem] = Field(default_factory=list)


ITEM_TYPES = {"decisions": "dec", "rules": "rule", "warnings": "warn"}   # key -> id prefix