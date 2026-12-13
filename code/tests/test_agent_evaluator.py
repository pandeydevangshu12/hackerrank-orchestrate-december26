from __future__ import annotations

import csv
import json
from pathlib import Path

from evaluation.agent_evaluator import (
    _assess_llm_text, _validate_creative_items, _verified_candidate_cap,
    evaluate_dataset, evaluate_request, load_source_index,
)
from recommendation.engine import RecommendationEngine


ROOT = Path(__file__).resolve().parents[2]


def baseline_case():
    with (ROOT / "dataset/sample_marketing_requests.csv").open(encoding="utf-8-sig", newline="") as stream:
        request = next(csv.DictReader(stream))
    engine = RecommendationEngine(ROOT)
    row, _ = engine.process(request)
    return request, row, engine.last_reasoning_context


def evaluate_pair(request, row, expected, context, *, source_index=None):
    return evaluate_request(request, row, deterministic_row=expected, engine_context=context,
        source_index=source_index or load_source_index(ROOT), latency_ms=1.0,
        global_schema_valid=True, output_ids_unique=True, request_coverage_valid=True)


def test_real_request_output_passes_independent_correctness_checks():
    request, row, context = baseline_case()
    result = evaluate_pair(request, row, row, context)
    assert result["passed"]
    assert result["failures"] == []
    assert result["processing_success"]
    assert result["llm_quality_heuristics"]["status"] == "not_run"
    assert result["metric_request_statuses"]["primary"] == "unavailable"


def test_evaluator_flags_fabricated_evidence_reference():
    request, expected, context = baseline_case()
    row = dict(expected)
    row["evidence_refs_json"] = json.dumps([{"source_id": "report_fabricated", "detail": "made up"}])
    result = evaluate_pair(request, row, expected, context)
    failed = {item["check"]: item["detail"] for item in result["failures"]}
    assert "evidence_reference_validity" in failed
    assert "deterministic_core_unchanged" in failed


def test_evaluator_flags_invalid_json_and_budget_overspend():
    request, expected, context = baseline_case()
    row = dict(expected)
    row["decision_metrics_json"] = "not-json"
    row["allocations_json"] = json.dumps([{"ad_variant_id": "ad_unlisted", "scope": {"scope_id": "scope_fake"},
                                           "allocation_usd": float(request["budget_usd"]) + 1}])
    row["unallocated_budget_usd"] = "0.00"
    result = evaluate_pair(request, row, expected, context)
    failed = {item["check"] for item in result["failures"]}
    assert {"json_fields", "output_object_contract", "allocation_shape_and_eligibility", "allocation_caps", "budget_reconciliation"} <= failed


def test_evaluator_detects_future_dated_reference_independently_of_engine_baseline():
    request, expected, context = baseline_case()
    source_index = load_source_index(ROOT)
    future_id = next(source_id for source_id, records in source_index.items()
                     if any((record.get("reported_on") or record.get("delivery_date") or "")[:10] > request["as_of"]
                            for _filename, record in records))
    request = dict(request)
    request["as_of"] = "1900-01-01"
    row = dict(expected)
    row["evidence_refs_json"] = json.dumps([{"source_id": future_id, "detail": "source row"}])
    expected = dict(expected)
    expected["evidence_refs_json"] = row["evidence_refs_json"]
    result = evaluate_pair(request, row, expected, context, source_index=source_index)
    failed = {item["check"]: item["detail"] for item in result["failures"]}
    assert "no_future_evidence" in failed


def test_evaluator_flags_causal_claims_in_descriptive_comparisons():
    request, expected, context = baseline_case()
    row = dict(expected)
    row["comparisons_json"] = json.dumps([{"status": "descriptive", "conclusion": "This change caused more orders."}])
    result = evaluate_pair(request, row, expected, context)
    failed = {item["check"] for item in result["failures"]}
    assert "descriptive_comparisons_noncausal" in failed


def test_subjective_quality_is_explicitly_heuristic_not_ground_truth():
    result = _assess_llm_text("Review the objective and test a change using report_1.",
                              {"objective": "reach"}, {"report_1"}, [])
    assert result["status"] == "heuristic_only"
    assert result["assessment_type"] == "automated_proxy_not_human_quality_review"
    assert result["grounding"] is True
    assert result["actionability"] is True


def test_evaluator_reports_unavailable_model_tokens_without_claiming_zero_usage():
    import evaluation.agent_evaluator as evaluator
    summary = evaluator._usage_summary({"requests_attempted": 3})
    assert summary["status"] == "unavailable_from_provider_adapter"
    assert summary["provider_calls"] is None
    assert summary["input_tokens"] is None
    assert summary["estimated_cost_usd"] is None


def test_allocation_cap_revalidates_scope_usd_limit_and_remaining_capacity():
    request = {"case_id": "case_1", "as_of": "2026-06-01"}
    candidate = {"candidate_id": "ad_1", "scope_id": "scope_1", "current_limit_ref": "limit_1",
                 "max_allocation_usd": "90"}
    sources = {
        "scope_1": [("case_scopes.sqlite", {"case_id": "case_1", "max_spend_usd": "100"})],
        "limit_1": [("ad_limits.sqlite", {"scope_id": "scope_1", "ad_id": "ad_1",
             "max_spend_usd": "80", "remaining_capacity": "15", "remaining_capacity_unit": "USD",
             "effective_on": "2026-01-01", "reported_on": "2026-01-02"})],
    }
    assert _verified_candidate_cap(candidate, request, sources) == 15
    sources["limit_1"][0][1]["remaining_capacity_unit"] = "credits"
    assert _verified_candidate_cap(candidate, request, sources) is None


def test_creative_performance_claim_without_hypothesis_is_rejected_even_without_citation():
    item = {"candidate_id": "ad_1", "suggestion": "This creative will increase CTR.",
            "evidence_strength": "confirmed", "evidence_refs": []}
    errors = _validate_creative_items([item], {"campaign_id": "campaign_01"}, set())
    assert any("performance language" in error for error in errors)


def test_dataset_report_counts_every_request_and_marks_determinism(tmp_path):
    request, row, _context = baseline_case()
    # A complete report needs the full dataset; use the published sample file generated by the CLI
    # in integration validation, while this test covers unavailable repeat metadata via a real CSV.
    output_path = tmp_path / "one.csv"
    from recommendation.output import OUTPUT_COLUMNS
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerow(row)
    # Restrict only this unit-test call's request loader so report generation stays focused.
    import evaluation.agent_evaluator as evaluator
    old = evaluator.load_requests
    evaluator.load_requests = lambda _root, _source: [request]
    try:
        report = evaluate_dataset(ROOT, "sample", output_path)
    finally:
        evaluator.load_requests = old
    assert report["request_count"] == 1
    assert report["determinism"]["checked"] is False
    assert report["correctness_fail_count"] == 0
