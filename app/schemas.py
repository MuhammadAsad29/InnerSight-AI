from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr, field_validator


def _validate_rules(rules: dict[str, Any]) -> dict[str, Any]:
    supported = {"required_terms", "min_input_length", "max_input_length"}
    if set(rules) - supported:
        raise ValueError("Unsupported validation rule.")
    terms = rules.get("required_terms", [])
    if not isinstance(terms, list) or not all(isinstance(item, str) for item in terms):
        raise ValueError("required_terms must be a list of strings.")
    if any(not item.strip() for item in terms):
        raise ValueError("required_terms must not contain blank terms.")
    for key in ("min_input_length", "max_input_length"):
        if key in rules and (
            not isinstance(rules[key], int) or isinstance(rules[key], bool) or rules[key] < 0
        ):
            raise ValueError(f"{key} must be a non-negative integer.")
    if (
        "min_input_length" in rules
        and "max_input_length" in rules
        and rules["min_input_length"] > rules["max_input_length"]
    ):
        raise ValueError("min_input_length cannot exceed max_input_length.")
    return rules


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SuiteCreate(StrictModel):
    name: str = Field(min_length=1, max_length=120)
    task_description: str = Field(min_length=1, max_length=2000)
    labels: list[str] = Field(min_length=2, max_length=50)
    validation_rules: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name", "task_description")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("This field must not be blank.")
        return value

    @field_validator("labels")
    @classmethod
    def validate_labels(cls, labels: list[str]) -> list[str]:
        clean = [label.strip() for label in labels]
        if any(not label for label in clean):
            raise ValueError("Labels must not be blank.")
        if len({label.casefold() for label in clean}) != len(clean):
            raise ValueError("Labels must be unique.")
        return clean

    @field_validator("validation_rules")
    @classmethod
    def validate_rules(cls, rules: dict[str, Any]) -> dict[str, Any]:
        return _validate_rules(rules)


class SuiteUpdate(StrictModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    task_description: str | None = Field(default=None, min_length=1, max_length=2000)
    labels: list[str] | None = Field(default=None, min_length=2, max_length=50)
    validation_rules: dict[str, Any] | None = None

    @field_validator("name", "task_description")
    @classmethod
    def strip_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            raise ValueError("This field must not be null.")
        value = value.strip()
        if not value:
            raise ValueError("This field must not be blank.")
        return value

    @field_validator("labels")
    @classmethod
    def validate_optional_labels(cls, labels: list[str] | None) -> list[str] | None:
        if labels is None:
            raise ValueError("Labels must not be null.")
        clean = [label.strip() for label in labels]
        if any(not label for label in clean):
            raise ValueError("Labels must not be blank.")
        if len({label.casefold() for label in clean}) != len(clean):
            raise ValueError("Labels must be unique.")
        return clean

    @field_validator("validation_rules")
    @classmethod
    def validate_optional_rules(cls, rules: dict[str, Any] | None) -> dict[str, Any] | None:
        if rules is None:
            raise ValueError("Validation rules must not be null.")
        return _validate_rules(rules)


class CaseCreate(StrictModel):
    input: str = Field(min_length=1, max_length=10000)
    expected_label: str | None = Field(default=None, max_length=120)
    source_type: str = Field(default="manual", max_length=60)
    notes: str | None = Field(default=None, max_length=2000)

    @field_validator("source_type")
    @classmethod
    def validate_source_type(cls, source_type: str) -> str:
        allowed = {
            "manual", "ambiguous", "missing_information", "typo", "paraphrase",
            "contradictory", "rare_combination", "out_of_scope",
        }
        if source_type not in allowed:
            raise ValueError("Unsupported case source type.")
        return source_type


class CaseUpdate(StrictModel):
    input: str | None = Field(default=None, min_length=1, max_length=10000)
    expected_label: str | None = Field(default=None, max_length=120)
    notes: str | None = Field(default=None, max_length=2000)

    @field_validator("input")
    @classmethod
    def validate_optional_input(cls, value: str | None) -> str | None:
        if value is None:
            raise ValueError("Input must not be null.")
        if not value.strip():
            raise ValueError("Input must not be blank.")
        return value


class CaseReview(StrictModel):
    status: str

    @field_validator("status")
    @classmethod
    def validate_status(cls, status: str) -> str:
        if status not in {"approved", "rejected"}:
            raise ValueError("Review status must be approved or rejected.")
        return status


class GenerationRequest(StrictModel):
    per_label: int = Field(default=2, ge=1, le=5)


class EvaluationRequest(StrictModel):
    model_ids: list[str] = Field(min_length=1, max_length=7)


class Prediction(StrictModel):
    predicted_label: StrictStr | None
    explanation: StrictStr = Field(min_length=1, max_length=1000)
    confidence: float = Field(ge=0, le=1, strict=True)
    abstain: StrictBool
