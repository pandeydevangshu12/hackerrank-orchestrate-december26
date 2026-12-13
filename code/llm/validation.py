from __future__ import annotations

import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from .schemas import LLMResponse


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    path: str
    message: str


_CAUSAL = re.compile(r"\b(caused|causes|causal(?:ly)?|drove|drives|resulted in|led to|proves? that)\b", re.I)
_PERFORMANCE_CLAIM = re.compile(r"\b(ctr|conversion(?:s| rate)?|revenue|roi|outperform(?:ed|s)?|higher(?: than)?|lower(?: than)?|increas(?:ed|es|ing)|decreas(?:ed|es|ing)|improv(?:ed|es|ing)|reduc(?:ed|es|ing)|achieved|recorded|generated|delivered|winner|beat|best|worst|better than|worse than|stronger|weaker|most effective|least effective)\b", re.I)
_ALLOCATION_DIRECTIVE = re.compile(r"\b(recommend(?:s|ed)?|should|must|increase|decrease|shift|move|reallocate|allocate|fund|spend|direct|put|place|assign)\b.{0,100}\b(budget|spend|allocation|funding|ad_[A-Za-z0-9_-]+|candidate)\b", re.I)
_EXECUTABLE_CANDIDATE_CLAIM = re.compile(r"\b(executable|allocatable|ready to fund|eligible to fund|approved for allocation|ready to scale)\b", re.I)
_AD_ID = re.compile(r"\bad_[A-Za-z0-9_-]+\b")
_SOURCE_ID = re.compile(r"\b(?:report|delivery|scope|case|comparison|ab-test|limit|spec|segment_report|secondary)_[A-Za-z0-9_-]+\b", re.I)
_NUMBER = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?%?(?![A-Za-z_])")
_NUMBER_WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
                 "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
                 "ten": "10", "eleven": "11", "twelve": "12", "fifteen": "15",
                 "twenty": "20", "thirty": "30", "fifty": "50", "hundred": "100"}


def validate_response(response: LLMResponse, context: dict[str, Any]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    request_id = context["request"]["request_id"]
    refs = {item["source_id"]: item for item in context["evidence_references"]}
    eligible = {item["candidate_id"] for item in context["eligible_candidates"]}
    statuses = {metric.get("primary", {}).get("name"): metric.get("primary", {}).get("status")
                for metric in context["deterministic_metrics"]}
    statuses.update({metric.get("secondary", {}).get("name"): metric.get("secondary", {}).get("status")
                     for metric in context["deterministic_metrics"] if metric.get("secondary")})
    for blocker in context.get("metric_blockers", {}).values():
        if isinstance(blocker, dict) and blocker.get("name"):
            statuses[blocker["name"]] = blocker.get("status", "unavailable")
    for path, cited in _all_citations(response):
        for source_id in cited:
            record = refs.get(source_id)
            if record is None:
                issues.append(ValidationIssue("unknown_evidence_reference", path,
                                              f"reference {source_id!r} is not in this request context"))
            elif record.get("request_id") != request_id:
                issues.append(ValidationIssue("cross_request_evidence_reference", path,
                                              f"reference {source_id!r} belongs to another request"))
    for i, recommendation in enumerate(response.recommendations):
        if recommendation["evidence_strength"] == "confirmed":
            cited = recommendation["supporting_evidence_refs"]
            if not cited or any(refs.get(ref, {}).get("status") != "confirmed" for ref in cited):
                issues.append(ValidationIssue("unsupported_confirmed_recommendation", f"recommendations[{i}]",
                                              "confirmed recommendation requires exclusively confirmed source references"))
    for i, comparison in enumerate(response.comparisons):
        comparison_text = " ".join([comparison["conclusion"], *comparison["limitations"], *comparison["entities"]])
        if comparison["basis"] == "descriptive" and _CAUSAL.search(comparison_text):
            issues.append(ValidationIssue("causal_claim_from_descriptive_comparison", f"comparisons[{i}].conclusion",
                                          "descriptive comparisons cannot support causal language"))
        if comparison["basis"] == "experimental" and not any(
                ref in context["completed_comparison_ids"] for ref in comparison["evidence_refs"]):
            issues.append(ValidationIssue("unsupported_experimental_comparison", f"comparisons[{i}]",
                                          "no completed experimental result is available in this request context"))
        if any(refs.get(ref, {}).get("status") != "confirmed" for ref in comparison["evidence_refs"]):
            issues.append(ValidationIssue("comparison_uses_unconfirmed_evidence", f"comparisons[{i}]",
                                          "comparison references must resolve to confirmed evidence"))
    for i, item in enumerate(response.creative_recommendations):
        candidate_id = item["candidate_id"]
        if candidate_id is not None and candidate_id not in eligible:
            issues.append(ValidationIssue("ineligible_candidate", f"creative_recommendations[{i}].candidate_id",
                                          f"candidate {candidate_id!r} is not eligible in this deterministic result"))
        if item["evidence_strength"] == "confirmed" and not any(
                refs.get(ref, {}).get("status") == "confirmed" for ref in item["evidence_refs"]):
            issues.append(ValidationIssue("unsupported_confirmed_creative_claim", f"creative_recommendations[{i}]",
                                          "confirmed creative-performance claim needs confirmed evidence"))
        if item["evidence_strength"] == "confirmed" and any(
                refs.get(ref, {}).get("status") != "confirmed" for ref in item["evidence_refs"]):
            issues.append(ValidationIssue("unsupported_confirmed_creative_claim", f"creative_recommendations[{i}]",
                                          "confirmed creative claims cannot cite pending or unavailable evidence"))
        visual_refs = [ref for ref in item["evidence_refs"] if refs.get(ref, {}).get("kind") == "creative_analysis"]
        for creative_ref in visual_refs:
            details = refs.get(creative_ref, {})
            if details.get("ad_id") != candidate_id or details.get("campaign_id") != context["request"].get("campaign_id"):
                issues.append(ValidationIssue("creative_asset_mapping_mismatch", f"creative_recommendations[{i}]",
                                              "creative analysis reference does not belong to the recommended ad and campaign"))
            if details.get("status") != "qualitative_only":
                issues.append(ValidationIssue("creative_analysis_unavailable", f"creative_recommendations[{i}]",
                                              "unavailable creative analyses cannot support a recommendation"))
            if item["evidence_strength"] == "confirmed":
                issues.append(ValidationIssue("creative_is_not_performance_evidence", f"creative_recommendations[{i}]",
                                              "visual observations cannot confirm marketing performance"))
        available_creatives = {analysis.get("creative_id") for analysis in context.get("creative_analyses", [])
                               if analysis.get("analysis_status") == "analyzed" and analysis.get("ad_id") == candidate_id}
        if candidate_id is not None and available_creatives and not available_creatives.intersection(visual_refs):
            issues.append(ValidationIssue("creative_recommendation_missing_asset_reference", f"creative_recommendations[{i}]",
                                          "recommendation for an analyzed ad must cite its matching creative_id"))
    for item in response.experiment_proposals:
        # Status is schema-locked to proposed. Text is not allowed to describe a proposal as completed.
        combined = " ".join(str(v) for v in item.values())
        if re.search(r"\b(already ran|was completed|completed experiment|experiment proved)\b", combined, re.I):
            issues.append(ValidationIssue("experiment_misrepresented_as_completed", "experiment_proposals",
                                          "experiment proposals cannot be represented as completed results"))
    all_text = list(_response_text(response))
    for text_path, text in all_text:
        if _ALLOCATION_DIRECTIVE.search(text):
            issues.append(ValidationIssue("allocation_override_attempt", text_path,
                                          "the reasoning layer cannot direct changes to budget or allocation"))
        for candidate_id in _AD_ID.findall(text):
            if candidate_id not in eligible:
                issues.append(ValidationIssue("ineligible_candidate_reference", text_path,
                                              f"candidate {candidate_id!r} is not in the eligible candidate set"))
        for source_id in _SOURCE_ID.findall(text):
            record = refs.get(source_id)
            if record is None:
                issues.append(ValidationIssue("fabricated_evidence_reference", text_path,
                                              f"reference {source_id!r} is not in this request context"))
            elif record.get("request_id") != request_id:
                issues.append(ValidationIssue("cross_request_evidence_reference", text_path,
                                              f"reference {source_id!r} belongs to another request"))
        allocation_gate = context.get("allocation_gate", {})
        if (not allocation_gate.get("executable_allocation_produced")
                and _EXECUTABLE_CANDIDATE_CLAIM.search(text)):
            issues.append(ValidationIssue("unsupported_candidate_eligibility_claim", text_path,
                                          "no candidate was made executable by the deterministic allocation engine"))
        lowered = text.casefold()
        for metric_name, status in statuses.items():
            if not metric_name or status == "confirmed" or metric_name.casefold() not in lowered:
                continue
            if re.search(r"\b(confirmed|calculated|verified|measured|achieved|delivered)\b", lowered):
                issues.append(ValidationIssue("unsupported_confirmed_metric", text_path,
                                              f"metric {metric_name!r} is {status}, not confirmed"))
                break
            if re.search(r"\b(zero|0(?:\.0+)?)\b", lowered) and re.search(
                    r"\b(missing|unavailable|unknown|not reported|not calculable)\b", lowered):
                issues.append(ValidationIssue("missing_value_treated_as_zero", text_path,
                                              f"unavailable metric {metric_name!r} cannot be described as zero"))
                break
        if text_path not in {"experiment_proposals"}:
            invalid_number = _unsupported_number(text, context)
            if invalid_number is not None:
                issues.append(ValidationIssue("unsupported_numeric_claim", text_path,
                                              f"numeric value {invalid_number!r} is not present in deterministic request results"))
        if text_path in {"response.rationale", "response.decision_summary.summary"} and _PERFORMANCE_CLAIM.search(text):
            if not response.supporting_evidence_refs or any(
                    refs.get(ref, {}).get("status") != "confirmed" for ref in response.supporting_evidence_refs):
                issues.append(ValidationIssue("unsupported_performance_claim", text_path,
                                              "factual performance claims require confirmed references for this request"))
        if text_path.startswith("response.recommendations[") and _PERFORMANCE_CLAIM.search(text):
            index = int(re.search(r"\[(\d+)\]", text_path).group(1))
            recommendation = response.recommendations[index]
            if (recommendation["evidence_strength"] not in {"confirmed", "hypothesis"}
                    or recommendation["evidence_strength"] == "confirmed"
                    and any(refs.get(ref, {}).get("status") != "confirmed"
                            for ref in recommendation["supporting_evidence_refs"])
                    or recommendation["evidence_strength"] == "hypothesis"
                    and not re.search(r"\b(hypothesis|test|could|might|may|propose|experiment)\b", text, re.I)):
                issues.append(ValidationIssue("unsupported_performance_claim", text_path,
                                              "performance claims need confirmed evidence or must be framed as hypotheses"))
    # Model-generated decision status must agree with whether deterministic allocations exist.
    has_allocations = bool(context["allocations"])
    remaining = Decimal(str(context["unallocated_budget_usd"] or "0"))
    expected_allocation_status = (
        "abstained" if not has_allocations else
        "allocated" if remaining <= Decimal("0.01") else "partially_allocated"
    )
    if response.decision_summary["status"] != expected_allocation_status:
        issues.append(ValidationIssue("allocation_status_changed", "decision_summary.status",
                                      f"deterministic allocation status is {expected_allocation_status}"))
    return issues


def _all_citations(response: LLMResponse):
    yield "supporting_evidence_refs", response.supporting_evidence_refs
    for i, recommendation in enumerate(response.recommendations):
        yield f"recommendations[{i}].supporting_evidence_refs", recommendation["supporting_evidence_refs"]
    for i, comparison in enumerate(response.comparisons):
        yield f"comparisons[{i}].evidence_refs", comparison["evidence_refs"]
    for i, creative in enumerate(response.creative_recommendations):
        yield f"creative_recommendations[{i}].evidence_refs", creative["evidence_refs"]


def _response_text(response: LLMResponse):
    for path, value in _flatten(response.__dict__):
        if isinstance(value, str):
            yield path, value


def _flatten(value: Any, path: str = "response"):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _flatten(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from _flatten(child, f"{path}[{index}]")
    else:
        yield path, value


def _unsupported_number(text: str, context: dict[str, Any]) -> str | None:
    allowed = set()
    # Values explicitly supplied in the request, brief, or bounded evidence context
    # may be repeated as context. Allocation- and metric-specific checks below still
    # require those claims to match the deterministic result.
    serialized_context = json.dumps(context, ensure_ascii=False, sort_keys=True)
    for token in _NUMBER.findall(serialized_context):
        try:
            allowed.add(_norm_number(Decimal(token.rstrip("%"))))
        except InvalidOperation:
            continue
    allocation_values = {"0"}
    allocated_total = Decimal("0")
    for allocation in context["allocations"]:
        try:
            amount = Decimal(str(allocation.get("allocation_usd")))
            allocated_total += amount
            allocation_values.add(_norm_number(amount))
        except (InvalidOperation, ValueError):
            pass
    allocation_values.add(_norm_number(allocated_total))
    metric_values: dict[str, set[str]] = {}
    for decision in context["deterministic_metrics"]:
        for key in ("primary", "secondary"):
            metric = decision.get(key)
            if metric and metric.get("value") is not None:
                try:
                    metric_name = str(metric.get("name", "")).casefold()
                    normalized = _norm_number(Decimal(str(metric["value"])))
                    metric_values.setdefault(metric_name, set()).add(normalized)
                    metric_values.setdefault(metric_name.replace("_", " "), set()).add(normalized)
                except (InvalidOperation, ValueError):
                    pass
    for blocker in context.get("metric_blockers", {}).values():
        if not isinstance(blocker, dict) or not blocker.get("name"):
            continue
        name = str(blocker["name"]).casefold()
        metric_values.setdefault(name, set())
        metric_values.setdefault(name.replace("_", " "), set())
    # Dates are part of the request context and can safely be referenced in rationale.
    as_of = context["request"].get("as_of")
    if isinstance(as_of, str):
        allowed.update(as_of.split("-"))
    for match in _NUMBER.finditer(text):
        token = match.group().rstrip("%")
        try:
            normalized = _norm_number(Decimal(token))
        except InvalidOperation:
            return token
        if normalized not in allowed:
            # Ignore numeric fragments in opaque evidence IDs.
            prefix = text[max(0, match.start() - 4):match.start()]
            if re.search(r"(?:report|case|scope|delivery|ab-test|arm|spec)[_-]?$", prefix, re.I):
                continue
            return token
        start, end = max(0, match.start() - 48), min(len(text), match.end() + 48)
        nearby = text[start:end].casefold()
        if re.search(r"\b(allocation|allocated|funded|spend|spent)\b", nearby) and normalized not in allocation_values:
            return token
        for metric_name, metric_allowed in metric_values.items():
            if metric_name and metric_name in nearby and normalized not in metric_allowed:
                return token
    for match in re.finditer(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b", text, re.I):
        word = match.group().casefold()
        normalized = _norm_number(Decimal(_NUMBER_WORDS[word]))
        nearby = text[max(0, match.start() - 48):min(len(text), match.end() + 48)].casefold()
        if re.search(r"\b(allocation|allocated|funded|spend|spent)\b", nearby) and normalized not in allocation_values:
            return word
        for metric_name, metric_allowed in metric_values.items():
            if metric_name and metric_name in nearby and normalized not in metric_allowed:
                return word
    return None


def _norm_number(value: Decimal) -> str:
    return format(value.normalize(), "f")
