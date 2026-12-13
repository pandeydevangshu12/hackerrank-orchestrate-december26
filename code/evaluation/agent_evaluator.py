"""Independent correctness and quality evaluation for production recommendation outputs.

This module evaluates existing CSV runs. It does not create a recommendation,
ground truth, or allocation. Deterministic values are recomputed through the
production RecommendationEngine and compared with the evaluated artifact.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sqlite3
import statistics
import time
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from llm.creative_media import asset_paths
from llm.validation import _CAUSAL, _PERFORMANCE_CLAIM
from recommendation.engine import RecommendationEngine
from recommendation.output import JSON_COLUMNS, OUTPUT_COLUMNS, validate_output_rows


DETERMINISTIC_COLUMNS = (
    "case_id", "allocations_json", "unallocated_budget_usd",
    "decision_metrics_json", "evidence_refs_json",
)
_SOURCE_REFERENCE = re.compile(
    r"\b(?:report|delivery|scope|case|comparison|ab-test|limit|spec|segment_report|secondary)_[A-Za-z0-9_-]+\b",
    re.I,
)
_SOURCE_TABLES = {
    "case_scopes.sqlite": ("case_scopes", "scope_id", ()),
    "ads.sqlite": ("ads", "ad_id", ()),
    "delivery_report.sqlite": ("delivery_report", "delivery_id", ("delivery_date",)),
    "outcome_reports.sqlite": ("outcome_reports", "report_id", ("reported_on",)),
    "secondary_reports.sqlite": ("secondary_reports", "report_id", ("reported_on",)),
    "video_segment_metrics.sqlite": ("video_segment_metrics", "segment_report_id", ("reported_on",)),
    "ad_limits.sqlite": ("ad_limits", "limit_id", ("effective_on", "reported_on")),
    "ab_tests.sqlite": ("ab_tests", "comparison_id", ("reported_on",)),
}


def load_requests(root: Path, source: str) -> list[dict[str, str]]:
    filename = "sample_marketing_requests.csv" if source == "sample" else "marketing_requests.csv"
    with (root / "dataset" / filename).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_output(path: Path) -> tuple[list[dict[str, str]], list[str] | None, bytes]:
    raw = path.read_bytes()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        return rows, reader.fieldnames, raw


def load_source_index(root: Path) -> dict[str, list[tuple[str, dict[str, Any]]]]:
    index: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for filename, (table, id_column, _date_columns) in _SOURCE_TABLES.items():
        path = root / "dataset" / filename
        if not path.is_file():
            continue
        with sqlite3.connect(path) as connection:
            connection.row_factory = sqlite3.Row
            for row in connection.execute(f'SELECT * FROM "{table}"'):
                record = dict(row)
                index[str(record[id_column])].append((filename, record))
    return dict(index)


def evaluate_request(request: dict[str, str], output_row: dict[str, str] | None, *,
                     deterministic_row: dict[str, str], engine_context: dict[str, Any],
                     source_index: dict[str, list[tuple[str, dict[str, Any]]]],
                     latency_ms: float, global_schema_valid: bool,
                     output_ids_unique: bool, request_coverage_valid: bool) -> dict[str, Any]:
    case_id = request["case_id"]
    checks: dict[str, dict[str, Any]] = {}

    def add(name: str, passed: bool, detail: str, *, severity: str = "error") -> None:
        checks[name] = {"passed": bool(passed), "detail": detail, "severity": severity}

    if output_row is None:
        add("output_row_present", False, "No output row exists for this request.")
        return _finish_request(request, checks, latency_ms, {}, {}, {}, {}, [], output_row=None)

    add("output_row_present", True, "Output row exists.")
    add("exact_eight_column_schema", global_schema_valid,
        "CSV header matches the published eight-column schema." if global_schema_valid else
        "CSV header does not match the published eight-column schema.")
    add("unique_case_coverage", output_ids_unique and request_coverage_valid,
        "Request IDs are unique and match the input set." if output_ids_unique and request_coverage_valid else
        "Output case IDs are duplicated, missing, unexpected, or do not match the input set.")
    add("row_schema", set(output_row) == set(OUTPUT_COLUMNS),
        "Row fields match the exact output contract." if set(output_row) == set(OUTPUT_COLUMNS) else
        "Row fields differ from the output contract.")

    parsed: dict[str, Any] = {}
    json_valid = True
    for column in JSON_COLUMNS:
        try:
            parsed[column] = json.loads(output_row[column])
            if not isinstance(parsed[column], list):
                raise ValueError(f"{column} is not a JSON array")
        except (KeyError, json.JSONDecodeError, TypeError, ValueError) as exc:
            json_valid = False
            parsed[column] = []
            checks.setdefault("json_fields", {"passed": False,
                "detail": f"Invalid JSON field {column}: {exc}", "severity": "error"})
    if "json_fields" not in checks:
        add("json_fields", json_valid, "All five JSON fields parse as arrays.")

    allocations = parsed.get("allocations_json", [])
    metrics = parsed.get("decision_metrics_json", [])
    creative_items = parsed.get("creative_recommendations_json", [])
    comparisons = parsed.get("comparisons_json", [])
    references = parsed.get("evidence_refs_json", [])
    budget = _decimal(request.get("budget_usd"))
    remaining = _decimal(output_row.get("unallocated_budget_usd"))
    try:
        if budget is None:
            raise ValueError("request budget is not a finite decimal")
        validate_output_rows([output_row], {case_id: budget})
        output_contract_valid, output_contract_detail = True, "JSON object structures pass the published output validator."
    except (KeyError, TypeError, ValueError, InvalidOperation) as exc:
        output_contract_valid, output_contract_detail = False, f"Output object structure is invalid: {exc}"
    add("output_object_contract", output_contract_valid, output_contract_detail)
    allocated = Decimal("0")
    allocation_shape_valid = True
    negative_allocations = False
    allocation_caps_valid = True
    eligible = engine_context.get("eligible_candidates", [])
    candidate_by_pair = {(str(item.get("candidate_id")), str(item.get("scope_id"))): item for item in eligible}
    for allocation in allocations:
        try:
            amount = _decimal(allocation.get("allocation_usd"))
            pair = (str(allocation.get("ad_variant_id")), str((allocation.get("scope") or {}).get("scope_id")))
            candidate = candidate_by_pair.get(pair)
            if amount is None or amount < 0 or candidate is None:
                allocation_shape_valid = False
                negative_allocations |= amount is not None and amount < 0
                allocation_caps_valid = False
                continue
            allocated += amount
            cap = _verified_candidate_cap(candidate, request, source_index)
            if cap is None or amount > cap:
                allocation_caps_valid = False
        except (AttributeError, TypeError, ValueError):
            allocation_shape_valid = False
            allocation_caps_valid = False
    add("allocation_shape_and_eligibility", allocation_shape_valid,
        "Allocations refer to screened candidates and have finite amounts." if allocation_shape_valid else
        "At least one allocation is malformed or refers to a candidate outside the production screen.")
    add("no_negative_allocations", not negative_allocations,
        "No allocation is negative." if not negative_allocations else "A negative allocation was found.")
    add("allocation_caps", allocation_caps_valid,
        "Allocations stay within screened candidate caps." if allocation_caps_valid else
        "An allocation exceeds a screened cap or lacks an eligible candidate/cap.")
    budget_valid = budget is not None and remaining is not None and remaining >= 0 and allocated <= budget and allocated + remaining == budget
    add("budget_reconciliation", budget_valid,
        "Allocated plus unallocated budget equals the request budget without overspend." if budget_valid else
        "Budget is invalid, negative, overspent, or does not reconcile exactly.")

    core_match = all(output_row.get(column) == deterministic_row.get(column) for column in DETERMINISTIC_COLUMNS)
    add("deterministic_core_unchanged", core_match,
        "Output core fields exactly match a fresh production-engine calculation." if core_match else
        "Allocation, budget, metrics, request ID, or evidence references differ from the production-engine calculation.")

    expected_refs = _json_list(deterministic_row.get("evidence_refs_json"))
    expected_ids = {str(item.get("source_id")) for item in expected_refs if isinstance(item, dict)}
    allowed_creative_ids = _eligible_creative_ids(request, eligible)
    ref_ids = {str(item.get("source_id")) for item in references if isinstance(item, dict)}
    evidence_ids_valid = all(isinstance(item, dict) and item.get("source_id") and item.get("detail") for item in references)
    fabricated_refs = sorted(ref_ids - expected_ids)
    add("evidence_reference_validity", evidence_ids_valid and not fabricated_refs,
        "Output evidence refs are well formed and match the request's production references." if evidence_ids_valid and not fabricated_refs else
        f"Malformed or fabricated evidence refs: {fabricated_refs[:10]}")

    future_refs = []
    missing_source_rows = []
    for source_id in sorted(ref_ids & expected_ids):
        matches = source_index.get(source_id, [])
        if not matches:
            # Request, campaign brief, and registry references are not SQLite rows.
            if (source_id != case_id and not source_id.endswith(".md")
                    and not source_id.startswith(("metric_spec_", "ms-"))):
                missing_source_rows.append(source_id)
            continue
        for filename, record in matches:
            date_columns = _SOURCE_TABLES[filename][2]
            for field in date_columns:
                value = record.get(field)
                if value and str(value)[:10] > request["as_of"]:
                    future_refs.append({"source_id": source_id, "field": field, "value": value})
    add("no_future_evidence", not future_refs,
        "Referenced dated source rows are on or before request as_of." if not future_refs else
        f"Future-dated evidence references: {future_refs[:5]}")
    add("source_rows_exist", not missing_source_rows,
        "Referenced source IDs resolve to a known source row or permitted request/brief/registry context." if not missing_source_rows else
        f"Source IDs could not be resolved: {missing_source_rows[:10]}")

    metric_statuses: Counter[str] = Counter()
    unsupported_confirmed = []
    unavailable_value_errors = []
    for item in metrics:
        if not isinstance(item, dict):
            unsupported_confirmed.append("malformed metric tuple")
            continue
        for key in ("primary", "secondary"):
            metric = item.get(key)
            if metric is None:
                continue
            if not isinstance(metric, dict):
                unsupported_confirmed.append(f"{key}: malformed metric object")
                continue
            status = str(metric.get("status", "missing"))
            metric_statuses[f"{key}:{status}"] += 1
            expected_tuples = _json_list(deterministic_row.get("decision_metrics_json"))
            expected_metric = next((entry.get(key) for entry in expected_tuples
                                    if entry.get("ad_variant_id") == item.get("ad_variant_id")
                                    and entry.get("scope") == item.get("scope")), None)
            if status == "confirmed" and (not isinstance(expected_metric, dict)
                                            or expected_metric.get("status") != "confirmed"
                                            or expected_metric.get("value") != metric.get("value")):
                unsupported_confirmed.append(f"{key}:{metric.get('name')}")
            if status in {"pending", "unavailable", "settlement_unknown"} and metric.get("value") is not None:
                unavailable_value_errors.append(f"{key}:{metric.get('name')} has value {metric.get('value')!r}")
            if key == "secondary" and status != "confirmed" and metric.get("meets_limit") is not None:
                unavailable_value_errors.append(f"secondary:{metric.get('name')} asserts meets_limit without confirmation")
    add("no_unsupported_confirmed_metrics", not unsupported_confirmed,
        "Confirmed metrics agree with the deterministic engine." if not unsupported_confirmed else
        f"Unsupported confirmed metrics: {unsupported_confirmed[:10]}")
    add("unavailable_evidence_not_zero", not unavailable_value_errors,
        "Unavailable/pending metrics have null values and no asserted secondary compliance." if not unavailable_value_errors else
        "; ".join(unavailable_value_errors[:10]))

    descriptive_causal = []
    invalid_experiments = []
    for index, comparison in enumerate(comparisons):
        if not isinstance(comparison, dict):
            invalid_experiments.append(f"comparisons[{index}] is not an object")
            continue
        basis = comparison.get("basis", comparison.get("status"))
        text = " ".join(str(comparison.get(key, "")) for key in ("conclusion", "decision_rule", "hypothesis", "limitations"))
        if basis == "descriptive" and _CAUSAL.search(text):
            descriptive_causal.append(index)
        if comparison.get("status") == "proposed":
            if "hypothesis" in comparison:
                required = ("hypothesis", "variable", "control", "treatment", "target_audience", "primary_success_metric")
                valid = all(isinstance(comparison.get(k), str) and comparison[k].strip() for k in required)
                valid &= isinstance(comparison.get("required_evidence"), list) and bool(comparison.get("required_evidence"))
            else:
                valid = all(bool(comparison.get(k)) for k in ("arms", "varied", "held_fixed", "decision_rule"))
            if not valid:
                invalid_experiments.append(f"proposed comparison {index} lacks required experiment fields")
    add("descriptive_comparisons_noncausal", not descriptive_causal,
        "Descriptive comparisons make no causal claim." if not descriptive_causal else
        f"Causal wording in descriptive comparisons at indexes {descriptive_causal}.")
    add("experiment_proposals_valid", not invalid_experiments,
        "Proposals contain a proposed status and required design fields." if not invalid_experiments else
        "; ".join(invalid_experiments[:10]))

    creative_errors = _validate_creative_items(creative_items, request, allowed_creative_ids)
    campaign_ads = {str(record.get("ad_id")) for records in source_index.values()
                    for filename, record in records if filename == "ads.sqlite"
                    and record.get("campaign_id") == request.get("campaign_id")
                    and record.get("ad_source") == "campaign"}
    creative_errors.extend(_validate_campaign_ownership(creative_items, campaign_ads))
    add("creative_asset_ownership_and_claims", not creative_errors,
        "Creative citations match eligible campaign assets and are not treated as performance evidence." if not creative_errors else
        "; ".join(creative_errors[:10]))
    narrative = output_row.get("rationale", "")
    narrative_creative_refs = set(_SOURCE_REFERENCE.findall(narrative))
    invalid_narrative_refs = sorted(narrative_creative_refs - expected_ids)
    add("narrative_references_grounded", not invalid_narrative_refs,
        "Source-like IDs in narrative resolve to this request's deterministic evidence." if not invalid_narrative_refs else
        f"Narrative contains unknown source IDs: {invalid_narrative_refs[:10]}")
    unsupported_citations = _validate_output_citations(comparisons, creative_items, expected_ids, allowed_creative_ids)
    add("structured_citations_grounded", not unsupported_citations,
        "Comparison and creative citations resolve to request evidence or validated creative assets." if not unsupported_citations else
        "; ".join(unsupported_citations[:10]))

    llm_text = narrative.partition("Reasoning layer:")[2].strip()
    quality = _assess_llm_text(llm_text, request, expected_ids, creative_items) if llm_text else {
        "status": "not_run", "assessment_type": "not_assessed",
        "reason": "No LLM reasoning text is present in this output; this is not a model-quality verdict.",
        "relevance": None, "grounding": None, "specificity": None,
        "actionability": None, "clarity": None,
    }
    has_confirmed_metric = any(metric.get("status") == "confirmed"
                               for item in metrics if isinstance(item, dict)
                               for metric in (item.get("primary"), item.get("secondary"))
                               if isinstance(metric, dict))
    performance_claim_unsupported = bool(llm_text and _PERFORMANCE_CLAIM.search(llm_text)
        and not has_confirmed_metric
        and not re.search(r"\b(hypothesis|test|could|might|may|not evidence|not a result|not confirmed)\b", llm_text, re.I))
    add("unsupported_performance_claims", not performance_claim_unsupported,
        "LLM prose makes no unsupported performance claim." if not performance_claim_unsupported else
        "LLM prose contains performance language without confirmed metric evidence or explicit hypothetical framing.")
    primary_status = _metric_status(metrics, "primary")
    secondary_status = _metric_status(metrics, "secondary")
    candidate_exclusions = engine_context.get("candidate_exclusions", {})
    blockers = engine_context.get("metric_blockers", {})
    request_metric_statuses = {kind: str(blocker.get("status", "unavailable"))
                               for kind, blocker in blockers.items() if isinstance(blocker, dict)}
    candidate_count = len(eligible)
    return _finish_request(
        request, checks, latency_ms, parsed, {"primary": primary_status, "secondary": secondary_status},
        candidate_exclusions, {"candidate_count": candidate_count}, future_refs,
        output_row=output_row, metric_statuses=metric_statuses,
        request_metric_statuses=request_metric_statuses,
        unsupported_confirmed=unsupported_confirmed, allocated=allocated,
        remaining=remaining, quality=quality,
    )


def _finish_request(request: dict[str, str], checks: dict[str, dict[str, Any]], latency_ms: float,
                    parsed: dict[str, Any], metric_status_by_kind: dict[str, Any],
                    candidate_exclusions: dict[str, int], candidate_counts: dict[str, int],
                    future_refs: list[Any], *, output_row: dict[str, str] | None,
                    metric_statuses: dict[str, int] | None = None,
                    request_metric_statuses: dict[str, str] | None = None,
                    unsupported_confirmed: list[str] | None = None,
                    allocated: Decimal | None = None, remaining: Decimal | None = None,
                    quality: dict[str, Any] | None = None) -> dict[str, Any]:
    failed = [{"check": name, **result} for name, result in checks.items() if not result["passed"]]
    allocations = parsed.get("allocations_json", []) if parsed else []
    creative = parsed.get("creative_recommendations_json", []) if parsed else []
    comparisons = parsed.get("comparisons_json", []) if parsed else []
    metrics = parsed.get("decision_metrics_json", []) if parsed else []
    references = parsed.get("evidence_refs_json", []) if parsed else []
    return {
        "case_id": request.get("case_id"), "campaign_id": request.get("campaign_id"),
        "objective": request.get("objective"), "as_of": request.get("as_of"),
        "passed": not failed, "failure_count": len(failed), "failures": failed,
        "processing_success": bool(output_row is not None and "could not be processed safely" not in output_row.get("rationale", "")),
        "latency_ms_engine_recalculation": round(latency_ms, 3),
        "eligible_candidate_count": candidate_counts.get("candidate_count", 0),
        "candidate_exclusions": dict(sorted(candidate_exclusions.items())),
        "allocations_count": len(allocations),
        "allocated_usd": str(allocated if allocated is not None else Decimal("0")),
        "unallocated_budget_usd": str(remaining) if remaining is not None else None,
        "metric_statuses": dict(sorted((metric_statuses or {}).items())),
        "metric_status_by_kind": metric_status_by_kind,
        "metric_request_statuses": request_metric_statuses or {},
        "secondary_metric_requested": bool(request.get("secondary_metric")),
        "confirmed_metric_rows": sum(1 for item in metrics if isinstance(item, dict)
                                      for kind in ("primary", "secondary")
                                      if isinstance(item.get(kind), dict) and item[kind].get("status") == "confirmed"),
        "evidence_reference_count": len(references),
        "creative_recommendation_count": len(creative),
        "experiment_proposal_count": sum(1 for item in comparisons if isinstance(item, dict) and item.get("status") == "proposed"),
        "llm_quality_heuristics": quality or {"status": "not_run", "assessment_type": "not_assessed"},
        "future_evidence_findings": future_refs,
    }


def _metric_status(metrics: list[Any], key: str) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for item in metrics:
        if isinstance(item, dict):
            metric = item.get(key)
            if isinstance(metric, dict):
                counts[str(metric.get("status", "missing"))] += 1
    return dict(sorted(counts.items()))


def _validate_creative_items(items: list[Any], request: dict[str, str], allowed_ids: set[str]) -> list[str]:
    errors = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            errors.append(f"creative_recommendations[{index}] is not an object")
            continue
        refs = item.get("evidence_refs", [])
        ad_id = item.get("candidate_id", item.get("ad_variant_id"))
        claim = " ".join(str(item.get(field, "")) for field in ("suggestion", "proposed_change", "element"))
        hypothetical = bool(re.search(r"\b(hypothesis|test|could|might|may|not evidence|not a result)\b", claim, re.I))
        performance_language = bool(_PERFORMANCE_CLAIM.search(claim))
        if performance_language and not hypothetical:
            errors.append(f"creative claim {index} presents performance language as a result")
        for ref in refs if isinstance(refs, list) else []:
            if isinstance(ref, str) and ":asset_" in ref:
                if ref not in allowed_ids or not ref.startswith(f"{request.get('campaign_id')}:{ad_id}:asset_"):
                    errors.append(f"creative reference {ref!r} does not map to eligible ad {ad_id!r}")
                if item.get("evidence_strength") == "confirmed":
                    errors.append(f"visual reference {ref!r} is marked confirmed")
    return errors


def _validate_campaign_ownership(items: list[Any], campaign_ad_ids: set[str]) -> list[str]:
    errors = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        ad_id = item.get("candidate_id", item.get("ad_variant_id"))
        if ad_id is not None and str(ad_id) not in campaign_ad_ids:
            errors.append(f"creative recommendation {index} ad {ad_id!r} is not owned by this campaign")
    return errors


def _validate_output_citations(comparisons: list[Any], creative_items: list[Any],
                               evidence_ids: set[str], creative_ids: set[str]) -> list[str]:
    errors = []
    for group_name, items in (("comparison", comparisons), ("creative", creative_items)):
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            refs = item.get("evidence_refs", [])
            if not isinstance(refs, list):
                errors.append(f"{group_name}[{index}] evidence_refs is not an array")
                continue
            for reference in refs:
                if not isinstance(reference, str) or reference not in evidence_ids | creative_ids:
                    errors.append(f"{group_name}[{index}] cites unknown reference {reference!r}")
    return errors


def _verified_candidate_cap(candidate: dict[str, Any], request: dict[str, str],
                            source_index: dict[str, list[tuple[str, dict[str, Any]]]]) -> Decimal | None:
    cap_values = [_decimal(candidate.get("max_allocation_usd"))]
    scope_id = str(candidate.get("scope_id", ""))
    limit_id = str(candidate.get("current_limit_ref", ""))
    scope_records = [record for filename, record in source_index.get(scope_id, [])
                     if filename == "case_scopes.sqlite" and record.get("case_id") == request.get("case_id")]
    limit_records = [record for filename, record in source_index.get(limit_id, [])
                     if filename == "ad_limits.sqlite" and record.get("scope_id") == scope_id
                     and record.get("ad_id") == candidate.get("candidate_id")]
    if len(scope_records) != 1 or len(limit_records) != 1:
        return None
    scope_cap = _decimal(scope_records[0].get("max_spend_usd"))
    limit = limit_records[0]
    limit_cap = _decimal(limit.get("max_spend_usd"))
    capacity = _decimal(limit.get("remaining_capacity"))
    if (limit.get("remaining_capacity_unit") or "").strip().upper() != "USD":
        return None
    for field in ("effective_on", "reported_on"):
        value = limit.get(field)
        if not value or str(value)[:10] > request.get("as_of", ""):
            return None
    cap_values.extend((scope_cap, limit_cap, capacity))
    if any(value is None or value <= 0 for value in cap_values):
        return None
    return min(value for value in cap_values if value is not None)


def _eligible_creative_ids(request: dict[str, str], candidates: list[dict[str, Any]]) -> set[str]:
    result: set[str] = set()
    campaign_id = request.get("campaign_id", "")
    for candidate in candidates:
        ad_id = candidate.get("candidate_id")
        if not ad_id or candidate.get("campaign_id") != campaign_id or candidate.get("ad_source") != "campaign":
            continue
        for index, _path in enumerate(asset_paths(candidate.get("media_path")), start=1):
            result.add(f"{campaign_id}:{ad_id}:asset_{index:02d}")
    return result


def _assess_llm_text(text: str, request: dict[str, str], evidence_ids: set[str], creative_items: list[Any]) -> dict[str, Any]:
    words = re.findall(r"\b[\w'-]+\b", text)
    lowered = text.casefold()
    candidate_tokens = {str(item.get("candidate_id", "")).casefold()
                        for item in creative_items if isinstance(item, dict)}
    cites_evidence = any(source_id in text for source_id in evidence_ids)
    return {
        "status": "heuristic_only", "assessment_type": "automated_proxy_not_human_quality_review",
        "reason": "These text heuristics are directional checks, not ground truth or a validated usefulness score.",
        "relevance": bool(str(request.get("objective", "")).replace("_", " ").casefold() in lowered
                           or request.get("objective", "").casefold() in lowered),
        "grounding": cites_evidence,
        "specificity": bool(candidate_tokens and any(token and token in lowered for token in candidate_tokens)),
        "actionability": bool(re.search(r"\b(test|measure|compare|review|gather|confirm|collect|inspect|hold)\b", lowered)),
        "clarity": bool(words and len(words) <= 500),
    }


def _json_list(value: str | None) -> list[Any]:
    try:
        result = json.loads(value or "[]")
        return result if isinstance(result, list) else []
    except (json.JSONDecodeError, TypeError):
        return []


def _decimal(value: Any) -> Decimal | None:
    try:
        amount = Decimal(str(value))
        return amount if amount.is_finite() else None
    except (InvalidOperation, ValueError, TypeError):
        return None


def evaluate_dataset(root: Path, source: str, output_path: Path, *, repeat_output_path: Path | None = None,
                     run_summary_path: Path | None = None) -> dict[str, Any]:
    requests = load_requests(root, source)
    rows, header, output_bytes = read_output(output_path)
    output_by_id: dict[str, dict[str, str]] = {}
    duplicate_ids: set[str] = set()
    for row in rows:
        case_id = row.get("case_id")
        if case_id in output_by_id:
            duplicate_ids.add(str(case_id))
        elif case_id:
            output_by_id[case_id] = row
    request_ids = {request["case_id"] for request in requests}
    output_ids = set(output_by_id)
    ids_match = request_ids == output_ids and not duplicate_ids and len(requests) == len(rows)
    global_schema_valid = header == OUTPUT_COLUMNS
    source_index = load_source_index(root)
    engine = RecommendationEngine(root)
    results = []
    for request in requests:
        started = time.perf_counter()
        deterministic_row, _budget = engine.process(request)
        elapsed_ms = (time.perf_counter() - started) * 1000
        context = engine.last_reasoning_context
        result = evaluate_request(
            request, output_by_id.get(request["case_id"]), deterministic_row=deterministic_row,
            engine_context=context, source_index=source_index, latency_ms=elapsed_ms,
            global_schema_valid=global_schema_valid, output_ids_unique=not duplicate_ids,
            request_coverage_valid=ids_match,
        )
        results.append(result)

    repeat = None
    if repeat_output_path is not None and repeat_output_path.is_file():
        repeated_bytes = repeat_output_path.read_bytes()
        repeat = {"checked": True, "byte_identical": repeated_bytes == output_bytes,
                  "sha256": hashlib.sha256(output_bytes).hexdigest(),
                  "repeat_sha256": hashlib.sha256(repeated_bytes).hexdigest()}
    else:
        repeat = {"checked": False, "byte_identical": None, "reason": "No repeat output was supplied."}
    run_summary: dict[str, Any] = {}
    if run_summary_path and run_summary_path.is_file():
        try:
            run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            run_summary = {"summary_parse_error": True}
    return _aggregate(source, requests, results, header, len(rows), sorted(duplicate_ids), repeat, run_summary)


def _aggregate(source: str, requests: list[dict[str, str]], results: list[dict[str, Any]],
               header: list[str] | None, output_rows: int, duplicate_ids: list[str],
               repeat: dict[str, Any], run_summary: dict[str, Any]) -> dict[str, Any]:
    status_counts: Counter[str] = Counter()
    request_status_counts: dict[str, Counter[str]] = {"primary": Counter(), "secondary": Counter()}
    exclusion_counts: Counter[str] = Counter()
    for result in results:
        status_counts.update(result["metric_statuses"])
        exclusion_counts.update(result["candidate_exclusions"])
        for kind, status in result.get("metric_request_statuses", {}).items():
            request_status_counts.setdefault(kind, Counter())[status] += 1
    passed = sum(result["passed"] for result in results)
    processing = sum(result["processing_success"] for result in results)
    alloc_count = sum(result["allocations_count"] for result in results)
    metric_rows = sum(sum(result["metric_statuses"].values()) for result in results)
    confirmed_metrics = sum(result["confirmed_metric_rows"] for result in results)
    all_checks = Counter()
    for result in results:
        for failure in result["failures"]:
            all_checks[failure["check"]] += 1
    campaigns = _breakdown(results, key="campaign_id")
    objectives = _breakdown(results, key="objective")
    latencies = [result["latency_ms_engine_recalculation"] for result in results]
    llm_execution = run_summary.get("llm") if isinstance(run_summary, dict) else None
    llm_report = _llm_summary(llm_execution, results)
    creative = _creative_summary(llm_execution, results)
    return {
        "evaluation_version": "phase5c-agent-evaluation-v1",
        "source": source,
        "request_count": len(requests), "output_row_count": output_rows,
        "request_processing_success_rate": _rate(processing, len(requests)),
        "correctness_pass_count": passed, "correctness_fail_count": len(results) - passed,
        "correctness_pass_rate": _rate(passed, len(results)),
        "checks_failed_by_name": dict(sorted(all_checks.items())),
        "output_schema": {"expected": OUTPUT_COLUMNS, "actual": header, "exact": header == OUTPUT_COLUMNS,
                          "duplicate_case_ids": duplicate_ids},
        "metrics": {"status_counts_by_kind": dict(sorted(status_counts.items())),
                    "request_status_counts": {kind: dict(sorted(counts.items())) for kind, counts in request_status_counts.items()},
                    "metric_rows": metric_rows, "confirmed_metric_rows": confirmed_metrics,
                    "confirmed_row_rate": _rate(confirmed_metrics, metric_rows),
                    "primary_requests_confirmed": request_status_counts["primary"].get("confirmed", 0),
                    "primary_request_calculation_rate": _rate(request_status_counts["primary"].get("confirmed", 0), len(results)),
                    "primary_abstained_requests": len(results) - request_status_counts["primary"].get("confirmed", 0),
                    "primary_request_abstention_rate": _rate(len(results) - request_status_counts["primary"].get("confirmed", 0), len(results)),
                    "secondary_requests_evaluated": sum(r["secondary_metric_requested"] for r in results),
                    "secondary_requests_confirmed": request_status_counts["secondary"].get("confirmed", 0),
                    "secondary_request_calculation_rate": _rate(request_status_counts["secondary"].get("confirmed", 0), sum(r["secondary_metric_requested"] for r in results))},
        "candidate_screen": {"eligible_candidate_pairs": sum(r["eligible_candidate_count"] for r in results),
                             "exclusion_counts": dict(sorted(exclusion_counts.items()))},
        "allocation": {"allocation_count": alloc_count,
                       "allocated_usd_total": str(sum((Decimal(r["allocated_usd"]) for r in results), Decimal("0"))),
                       "unallocated_usd_total": str(sum((Decimal(r["unallocated_budget_usd"] or "0") for r in results), Decimal("0"))),
                       "unexpected_allocations": sum(r["allocations_count"] for r in results
                                                      if any(f["check"] in {"allocation_shape_and_eligibility", "allocation_caps", "budget_reconciliation"}
                                                             for f in r["failures"]))},
        "evidence": {"references_total": sum(r["evidence_reference_count"] for r in results),
                     "future_reference_findings": sum(len(r["future_evidence_findings"]) for r in results),
                     "fabricated_reference_failures": all_checks.get("evidence_reference_validity", 0) + all_checks.get("narrative_references_grounded", 0)},
        "llm_quality": llm_report,
        "creative_intelligence": creative,
        "experiment_proposals": {"count": sum(r["experiment_proposal_count"] for r in results),
                                  "invalid_request_count": all_checks.get("experiment_proposals_valid", 0)},
        "determinism": repeat,
        "latency_ms_engine_recalculation": {
            "mean": round(statistics.fmean(latencies), 3) if latencies else None,
            "p50": round(_percentile(latencies, .50), 3) if latencies else None,
            "p95": round(_percentile(latencies, .95), 3) if latencies else None,
            "note": "Measures local deterministic engine recomputation inside the evaluator, not original CLI wall time.",
        },
        "tokens_and_cost": _usage_summary(llm_execution),
        "campaign_breakdown": campaigns, "objective_breakdown": objectives,
        "per_request": results,
    }


def _breakdown(results: list[dict[str, Any]], *, key: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        groups[str(result.get(key) or "unknown")].append(result)
    output = {}
    for label, rows in sorted(groups.items()):
        output[label] = {
            "requests": len(rows), "processing_successes": sum(r["processing_success"] for r in rows),
            "correctness_passes": sum(r["passed"] for r in rows),
            "eligible_candidate_pairs": sum(r["eligible_candidate_count"] for r in rows),
            "confirmed_metric_rows": sum(r["confirmed_metric_rows"] for r in rows),
            "allocations": sum(r["allocations_count"] for r in rows),
            "allocated_usd": str(sum((Decimal(r["allocated_usd"]) for r in rows), Decimal("0"))),
        }
    return output


def _llm_summary(llm: Any, results: list[dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(llm, dict):
        return {"status": "not_run", "real_provider_quality_claimed": False,
                "schema_validation_success_rate": None,
                "quality_dimensions": {name: None for name in ("relevance", "grounding", "specificity", "actionability", "clarity")},
                "unsupported_claim_failures": 0,
                "note": "Production evaluation used deterministic mode; no model responses were evaluated."}
    processed = int(llm.get("requests_attempted", 0))
    success = int(llm.get("successful_responses", 0))
    qualities = [r["llm_quality_heuristics"] for r in results if r["llm_quality_heuristics"].get("status") == "heuristic_only"]
    keys = ("relevance", "grounding", "specificity", "actionability", "clarity")
    status = "not_run" if processed == 0 else "evaluated_with_recorded_provider_run"
    return {"status": status, "provider_status": llm.get("provider_status"),
            "provider_model": llm.get("provider_model"), "requests_attempted": processed,
            "successful_responses": success,
            "schema_validation_success_rate": _rate(success, processed),
            "quality_dimensions": {key: _rate(sum(bool(item.get(key)) for item in qualities), len(qualities)) for key in keys},
            "quality_assessment_type": "automated_proxy_not_human_quality_review",
            "provider_kind": llm.get("provider_kind", "unreported"),
            "real_provider_quality_claimed": bool(llm.get("provider_status") == "available"
                                                   and llm.get("provider_kind") == "OpenAICompatibleProvider"),
            "schema_failures": llm.get("schema_failures", 0),
            "evidence_validation_failures": llm.get("evidence_validation_failures", 0),
            "provider_errors": llm.get("provider_errors", 0),
            "unsupported_claim_failures": sum(1 for r in results if any(
                f["check"] in {"descriptive_comparisons_noncausal", "creative_asset_ownership_and_claims", "narrative_references_grounded"}
                for f in r["failures"]))}


def _creative_summary(llm: Any, results: list[dict[str, Any]]) -> dict[str, Any]:
    creative = llm.get("creative_analysis") if isinstance(llm, dict) else None
    if not isinstance(creative, dict):
        return {"status": "not_run", "assets_analyzed": 0, "asset_linkage_failures": 0,
                "cache_hit_rate": None, "timestamp_checks": "not_run",
                "note": "Creative analysis was not enabled in the evaluated production run. Creative behavior is covered by mock-provider tests; no performance conclusions are inferred."}
    considered = int(creative.get("assets_considered", 0))
    analyzed = int(creative.get("assets_analyzed", 0))
    return {"status": "executed", "assets_considered": considered, "assets_analyzed": analyzed,
            "analysis_success_rate": _rate(analyzed, considered),
            "cache_hits": int(creative.get("cache_hits", 0)),
            "cache_hit_rate": _rate(int(creative.get("cache_hits", 0)), considered),
            "provider_calls": int(creative.get("provider_calls", 0)),
            "unavailable": int(creative.get("unavailable", 0)),
            "provider_errors": int(creative.get("provider_errors", 0)),
            "limit_skips": int(creative.get("limit_skips", 0)),
            "eligible_candidate_count": sum(r["eligible_candidate_count"] for r in results),
            "asset_linkage_failures": sum(1 for r in results if any(f["check"] == "creative_asset_ownership_and_claims" for f in r["failures"])),
            "timestamp_checks": "schema-enforced during analysis; sampled output metadata is not persisted in the CSV",
            "duplicate_analysis_avoidance": "cache hit counters reflect reuse; request-level duplicate paths deduplicated by the service"}


def _usage_summary(llm: Any) -> dict[str, Any]:
    if not isinstance(llm, dict):
        return {"status": "not_run", "provider_calls": 0, "input_tokens": None,
                "output_tokens": None, "estimated_cost_usd": None,
                "note": "No LLM run summary was supplied; deterministic execution made no provider calls."}
    usage = llm.get("usage", {}) if isinstance(llm.get("usage"), dict) else {}
    return {"status": "reported" if usage else "unavailable_from_provider_adapter",
            "requests_attempted": llm.get("requests_attempted"), "provider_calls": None,
            "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
            "estimated_cost_usd": usage.get("estimated_cost_usd"),
            "note": "The current provider adapter does not report token usage or prices." if not usage else None}


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round((len(ordered) - 1) * percentile)))
    return ordered[index]


def combine_evaluations(sample: dict[str, Any], scored: dict[str, Any]) -> dict[str, Any]:
    sample_count, scored_count = sample["request_count"], scored["request_count"]
    total = sample_count + scored_count
    passed = sample["correctness_pass_count"] + scored["correctness_pass_count"]
    succeeded = (round((sample["request_processing_success_rate"] or 0) * sample_count)
                 + round((scored["request_processing_success_rate"] or 0) * scored_count))
    failed_checks = Counter(sample["checks_failed_by_name"])
    failed_checks.update(scored["checks_failed_by_name"])
    return {
        "evaluation_version": "phase5c-agent-evaluation-v1",
        "request_count": total,
        "sample_requests": sample_count,
        "scored_requests": scored_count,
        "request_processing_success_rate": _rate(succeeded, total),
        "correctness_pass_count": passed,
        "correctness_fail_count": total - passed,
        "correctness_pass_rate": _rate(passed, total),
        "campaign_count": len(set(sample["campaign_breakdown"]) | set(scored["campaign_breakdown"])),
        "campaign_breakdown": _merge_breakdowns(sample["campaign_breakdown"], scored["campaign_breakdown"]),
        "objective_breakdown": _merge_breakdowns(sample["objective_breakdown"], scored["objective_breakdown"]),
        "checks_failed_by_name": dict(sorted(failed_checks.items())),
        "determinism": {"sample": sample.get("determinism"), "scored": scored.get("determinism")},
        "totals": {
            "eligible_candidate_pairs": (sample["candidate_screen"]["eligible_candidate_pairs"]
                                          + scored["candidate_screen"]["eligible_candidate_pairs"]),
            "allocation_count": sample["allocation"]["allocation_count"] + scored["allocation"]["allocation_count"],
            "confirmed_metric_rows": sample["metrics"]["confirmed_metric_rows"] + scored["metrics"]["confirmed_metric_rows"],
            "future_reference_findings": sample["evidence"]["future_reference_findings"] + scored["evidence"]["future_reference_findings"],
        },
        "quality_scope": "Correctness checks are measured against the production engine and source records. No subjective ground-truth recommendation labels were invented.",
        "llm_quality": "not assessed unless a run summary records LLM output; deterministic run is not a model-quality evaluation",
        "creative_quality": "mock-provider tests validate the pipeline contract; current real-data run has no production-eligible candidate assets",
    }


def _merge_breakdowns(*parts: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Counter[str]] = defaultdict(Counter)
    for part in parts:
        for label, values in part.items():
            for key, value in values.items():
                if key in {"allocated_usd"}:
                    merged[label][key] += Decimal(value)
                else:
                    merged[label][key] += int(value)
    return {label: {key: str(value) if isinstance(value, Decimal) else value
                    for key, value in sorted(values.items())}
            for label, values in sorted(merged.items())}


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate production recommendation CSV outputs.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--sample-output", type=Path, required=True)
    parser.add_argument("--scored-output", type=Path, required=True)
    parser.add_argument("--sample-repeat", type=Path)
    parser.add_argument("--scored-repeat", type=Path)
    parser.add_argument("--sample-run-summary", type=Path)
    parser.add_argument("--scored-run-summary", type=Path)
    args = parser.parse_args()
    output_dir = args.root / "outputs" / "phase5c"
    sample = evaluate_dataset(args.root, "sample", args.sample_output, repeat_output_path=args.sample_repeat,
                              run_summary_path=args.sample_run_summary)
    scored = evaluate_dataset(args.root, "scored", args.scored_output, repeat_output_path=args.scored_repeat,
                              run_summary_path=args.scored_run_summary)
    summary = combine_evaluations(sample, scored)
    write_json(output_dir / "sample_evaluation.json", sample)
    write_json(output_dir / "scored_evaluation.json", scored)
    write_json(output_dir / "evaluation_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
