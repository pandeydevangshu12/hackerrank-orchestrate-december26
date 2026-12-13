from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


CREATIVE_ANALYSIS_VERSION = "creative-analysis-v1"
CREATIVE_SCHEMA_VERSION = "visual-observations-v1"
_PERFORMANCE = re.compile(
    r"\b(ctr|conversion rate|conversions|sales|revenue|roi|click-through rate|will increase|will improve|"
    r"will boost|drives more|causes more|higher engagement|more clicks|better performance)\b", re.I
)


class CreativeSchemaError(ValueError):
    pass


@dataclass(frozen=True)
class CreativeAssetResponse:
    observations: list[dict[str, Any]]
    strengths: list[dict[str, Any]]
    weaknesses: list[dict[str, Any]]
    cta_analysis: dict[str, Any]
    audience_fit: dict[str, Any]
    improvement_suggestions: list[dict[str, Any]]
    limitations: list[str]

    @classmethod
    def parse(cls, raw: str, *, media_type: str, valid_timestamps: tuple[str, ...]) -> "CreativeAssetResponse":
        try:
            value = json.loads(raw, object_pairs_hook=_unique_object,
                               parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            raise CreativeSchemaError(f"creative response is not strict JSON: {exc}") from exc
        _object(value, {"observations", "strengths", "weaknesses", "cta_analysis", "audience_fit",
                        "improvement_suggestions", "limitations"}, "creative_response")
        for field in ("observations", "strengths", "weaknesses"):
            _claims(value[field], field, media_type, valid_timestamps)
        _object(value["cta_analysis"], {"visibility", "wording", "assessment", "kind", "timestamps"}, "cta_analysis")
        _enum(value["cta_analysis"]["visibility"], {"visible", "not_visible", "unclear", "not_applicable"}, "cta_analysis.visibility")
        _nullable_text(value["cta_analysis"]["wording"], "cta_analysis.wording")
        _text(value["cta_analysis"]["assessment"], "cta_analysis.assessment")
        _enum(value["cta_analysis"]["kind"], {"observable", "interpretation"}, "cta_analysis.kind")
        _timestamps(value["cta_analysis"]["timestamps"], "cta_analysis.timestamps", media_type, valid_timestamps)
        if value["cta_analysis"]["visibility"] == "not_visible" and value["cta_analysis"]["wording"] is not None:
            raise CreativeSchemaError("CTA wording must be null when CTA visibility is not_visible")
        _object(value["audience_fit"], {"assessment", "rationale"}, "audience_fit")
        _enum(value["audience_fit"]["assessment"], {"plausible", "mixed", "unclear", "not_assessed"}, "audience_fit.assessment")
        _text(value["audience_fit"]["rationale"], "audience_fit.rationale")
        _list(value["improvement_suggestions"], "improvement_suggestions")
        for index, suggestion in enumerate(value["improvement_suggestions"]):
            path = f"improvement_suggestions[{index}]"
            _object(suggestion, {"suggestion", "basis", "timestamps"}, path)
            _text(suggestion["suggestion"], f"{path}.suggestion")
            _enum(suggestion["basis"], {"visual_observation", "hypothesis"}, f"{path}.basis")
            _timestamps(suggestion["timestamps"], f"{path}.timestamps", media_type, valid_timestamps,
                        required=(media_type == "video" and suggestion["basis"] == "visual_observation"))
        _strings(value["limitations"], "limitations")
        return cls(**value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "observations": self.observations,
            "strengths": self.strengths,
            "weaknesses": self.weaknesses,
            "cta_analysis": self.cta_analysis,
            "audience_fit": self.audience_fit,
            "improvement_suggestions": self.improvement_suggestions,
            "limitations": self.limitations,
        }


def _claims(value: Any, path: str, media_type: str, valid_timestamps: tuple[str, ...]) -> None:
    _list(value, path)
    for index, claim in enumerate(value):
        claim_path = f"{path}[{index}]"
        _object(claim, {"text", "kind", "timestamps"}, claim_path)
        _text(claim["text"], f"{claim_path}.text")
        _enum(claim["kind"], {"observable", "interpretation"}, f"{claim_path}.kind")
        _timestamps(claim["timestamps"], f"{claim_path}.timestamps", media_type, valid_timestamps,
                    required=(media_type == "video"))
        if _PERFORMANCE.search(claim["text"]):
            raise CreativeSchemaError(f"{claim_path} must not make performance or causal claims")


def _timestamps(value: Any, path: str, media_type: str, valid: tuple[str, ...], *, required: bool = False) -> None:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise CreativeSchemaError(f"{path} must be an array of timestamp strings")
    if media_type == "image" and value:
        raise CreativeSchemaError(f"{path} must be empty for image analysis")
    if required and not value:
        raise CreativeSchemaError(f"{path} must identify sampled video frames")
    if any(item not in valid for item in value):
        raise CreativeSchemaError(f"{path} contains a timestamp that was not sampled")


def _object(value: Any, fields: set[str], path: str) -> None:
    if not isinstance(value, dict):
        raise CreativeSchemaError(f"{path} must be an object")
    missing, unknown = fields - value.keys(), value.keys() - fields
    if missing or unknown:
        raise CreativeSchemaError(f"{path} keys invalid; missing={sorted(missing)}, unknown={sorted(unknown)}")


def _list(value: Any, path: str) -> None:
    if not isinstance(value, list):
        raise CreativeSchemaError(f"{path} must be an array")


def _strings(value: Any, path: str) -> None:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise CreativeSchemaError(f"{path} must be an array of non-empty strings")


def _text(value: Any, path: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise CreativeSchemaError(f"{path} must be a non-empty string")
    if _PERFORMANCE.search(value):
        raise CreativeSchemaError(f"{path} must not make performance or causal claims")


def _nullable_text(value: Any, path: str) -> None:
    if value is not None:
        _text(value, path)


def _enum(value: Any, allowed: set[str], path: str) -> None:
    if not isinstance(value, str) or value not in allowed:
        raise CreativeSchemaError(f"{path} must be one of {sorted(allowed)}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result
