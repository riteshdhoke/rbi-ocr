"""Compact document results for the requested-field upload service."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator
from pydantic import Field as ModelField

from app.contracts.envelope import Field, ResultEnvelope

REQUESTED_SCHEMA_VERSION = "2.0.0"


class RequestedValues(BaseModel):
    """The public result returned to the upload client."""

    model_config = ConfigDict(extra="forbid")

    status: str
    fields: dict[str, str | list[str]]


class RequestedResult(RequestedValues):
    """Values plus the metadata needed for versioning and resubmission."""

    schema_version: Literal["2.0.0"] = REQUESTED_SCHEMA_VERSION
    status: Literal["running", "completed", "bounced"]
    result_version: int = ModelField(ge=1)
    is_final: bool
    document_id: str
    job_id: str | None = None
    requested_fields: tuple[str, ...]
    extraction_revision: str

    @model_validator(mode="after")
    def _status_matches_finality(self) -> Self:
        if self.is_final == (self.status == "running"):
            raise ValueError("Only a running extraction can publish an interim result")
        if self.status == "bounced" and self.fields:
            raise ValueError("A bounced extraction has no field values")
        return self

    def values(self, *, status: str | None = None) -> RequestedValues:
        return RequestedValues(status=self.status if status is None else status, fields=self.fields)


PublishedResult = ResultEnvelope | RequestedResult


def native_values(groups: Mapping[str, Sequence[Field]]) -> dict[str, str | list[str]]:
    """Keep the best evidence per value upstream and display values in source order."""
    fields: dict[str, str | list[str]] = {}
    for name, candidates in groups.items():
        ordered = sorted(
            candidates,
            key=lambda field: (
                field.evidence.page_no,
                field.evidence.span.line_index,
                field.evidence.span.start,
            ),
        )
        values = [field.value for field in ordered if field.value is not None]
        if values:
            fields[name] = values[0] if len(values) == 1 else values
    return fields


def public_result(result: PublishedResult, *, status: str) -> RequestedValues:
    if isinstance(result, RequestedResult):
        return result.values(status=status)
    fields = native_values(result.document.extracted_fields) if result.document is not None else {}
    return RequestedValues(status=status, fields=fields)
