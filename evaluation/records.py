"""Versioned evaluation records. Only Document belongs in the search index."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[1] = 1


class Passage(Record):
    passage_id: str = Field(min_length=1)
    kind: Literal["title", "abstract", "heading", "paragraph", "caption"]
    text: str
    section: str | None = None
    page: PositiveInt | None = None
    figure_file: str | None = None


class Document(Record):
    document_id: str = Field(min_length=1)
    source: str
    title: str
    passages: list[Passage]

    @model_validator(mode="after")
    def unique_ids(self):
        if len({p.passage_id for p in self.passages}) != len(self.passages):
            raise ValueError("Duplicate passage ID")
        return self


class Evidence(Record):
    text: str
    candidate_ids: list[str]

    @property
    def status(self):
        return ("unmatched", "unique", "ambiguous")[min(2, len(self.candidate_ids))]


class Reference(Record):
    annotation_id: str = Field(min_length=1)
    kind: Literal["extractive", "abstractive", "yes_no", "unanswerable"]
    value: list[str] | str | bool | None
    evidence: list[Evidence]
    highlights: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_value(self):
        expected = {"extractive": list, "abstractive": str, "yes_no": bool,
                    "unanswerable": type(None)}
        if type(self.value) is not expected[self.kind] or self.value in ("", []):
            raise ValueError("Invalid reference value for answer kind")
        return self


class Question(Record):
    document_id: str = Field(min_length=1)
    question_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    references: list[Reference] = Field(min_length=1)

    def check_document(self, document):
        if self.document_id != document.document_id:
            raise ValueError("Wrong document")
        ids = {p.passage_id for p in document.passages}
        for ref in self.references:
            for item in ref.evidence:
                if not ids.issuperset(item.candidate_ids):
                    raise ValueError("Unknown evidence passage")
