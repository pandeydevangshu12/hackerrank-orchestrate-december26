from __future__ import annotations

import json
from collections import defaultdict
from decimal import Decimal
from typing import Any


MAX_CONTEXT_CHARS = 12000
MAX_BRIEF_CHARS = 2400
MAX_REFS = 60


def build_engine_context(package, candidates, candidate_stats, primary_eval, secondary_eval,
                         allocations: list[dict] | None = None) -> dict[str, Any]:
    statuses: dict[str, set[str]] = defaultdict(set)
    for record in (package.deliveries + package.outcomes + package.secondary_reports + package.video_segments):
        status = record.status.value if record.status is not None else "unknown"
        statuses[record.source_id].add(status)
    status_by_id = {
        source_id: next(iter(states)) if len(states) == 1 else "ambiguous_reference"
        for source_id, states in statuses.items()
    }
    brief = package.campaign_brief
    candidate_rows = []
    for candidate in candidates:
        ad = candidate.ad
        candidate_rows.append({
            "candidate_id": candidate.ad_id,
            "scope_id": candidate.scope.get("scope_id"),
            "campaign_id": ad.get("campaign_id"),
            "ad_source": ad.get("ad_source"),
            "media_path": ad.get("media_path"),
            "eligible_scope": {key: _clip(candidate.scope.get(key), 120) for key in
                               ("country", "region", "audience", "platform", "channel", "device", "os", "language", "age_band")
                               if candidate.scope.get(key) not in (None, "")},
            "current_limit_ref": candidate.limit.get("limit_id"),
            "max_allocation_usd": str(candidate.max_allocation_usd),
            "creative_metadata": {
                key: _clip(ad.get(key), 400) for key in ("ad_copy", "headline", "copy", "caption", "cta", "format")
                if ad.get(key) not in (None, "")
            },
        })
    exclusions = {key: value for key, value in candidate_stats.items()
                  if key.startswith("excluded_") and value}
    metric_blockers = {"primary": {
        "name": primary_eval.name, "status": primary_eval.status, "reason": primary_eval.reason,
        "metric_spec_id": primary_eval.metric_spec_id,
    }}
    if secondary_eval is not None:
        metric_blockers["secondary"] = {
            "name": secondary_eval.name, "status": secondary_eval.status,
            "reason": secondary_eval.reason, "metric_spec_id": secondary_eval.metric_spec_id,
        }
    metrics_pass = primary_eval.calculable and (secondary_eval is None or secondary_eval.calculable)
    allocations = allocations or []
    return {
        "campaign_brief": brief,
        "eligible_candidates": candidate_rows,
        "candidate_exclusions": exclusions,
        "allocation_gate": {
            "metric_gates_passed": bool(metrics_pass),
            "executable_allocation_produced": bool(allocations),
            "allocation_count": len(allocations),
            "note": "Candidates here passed the operational scope/ad/capacity screen only. They are not executable without confirmed metric and all requested constraint gates.",
        },
        "metric_blockers": metric_blockers,
        "creative_analyses": [],
        "evidence_status_by_id": status_by_id,
        # The current ab_tests source records arm assignments but no authoritative
        # finalized outcome field, so none is represented as a completed result.
        "completed_comparison_ids": [],
    }


def build_reasoning_context(request: dict[str, Any], output_row: dict[str, str], engine_context: dict[str, Any] | None = None) -> dict[str, Any]:
    engine_context = engine_context or {}
    try:
        refs = json.loads(output_row["evidence_refs_json"])
        metrics = json.loads(output_row["decision_metrics_json"])
        allocations = json.loads(output_row["allocations_json"])
        creative = json.loads(output_row["creative_recommendations_json"])
        comparisons = json.loads(output_row["comparisons_json"])
    except (KeyError, json.JSONDecodeError) as exc:
        raise ValueError(f"deterministic output cannot be added to reasoning context: {exc}") from exc
    evidence_meta = engine_context.get("evidence_status_by_id", {})
    context_refs = []
    for ref in refs[:MAX_REFS]:
        context_refs.append({
            "source_id": ref["source_id"],
            "detail": _clip(ref.get("detail", ""), 400),
            "request_id": request.get("case_id"),
            "status": evidence_meta.get(ref["source_id"], "context_only"),
        })
    creative_analyses = engine_context.get("creative_analyses", [])
    for analysis in creative_analyses[:10]:
        context_refs.append({
            "source_id": analysis["creative_id"],
            "detail": f"Qualitative {analysis.get('media_type')} observations for asset {analysis.get('asset_reference')}; not performance evidence.",
            "request_id": request.get("case_id"),
            "status": "qualitative_only" if analysis.get("analysis_status") == "analyzed" else "creative_analysis_unavailable",
            "kind": "creative_analysis", "ad_id": analysis.get("ad_id"),
            "campaign_id": analysis.get("campaign_id"),
        })
    brief = engine_context.get("campaign_brief")
    if isinstance(brief, dict):
        brief = brief.get("text")
    result = {
        "request": {
            "request_id": request.get("case_id"),
            "request_text": _clip(request.get("question", ""), 1600),
            "campaign_id": request.get("campaign_id"),
            "objective": request.get("objective"),
            "success_event": request.get("success_event"),
            "budget_usd": _plain_number(request.get("budget_usd")),
            "as_of": request.get("as_of"),
            "secondary_metric": request.get("secondary_metric") or None,
            "secondary_operator": request.get("secondary_operator") or None,
            "secondary_limit": _plain_number(request.get("secondary_limit_pct")),
        },
        "campaign_brief": _clip(brief or "", MAX_BRIEF_CHARS),
        "eligible_candidates": engine_context.get("eligible_candidates", []),
        "candidate_exclusions": engine_context.get("candidate_exclusions", {}),
        "deterministic_metrics": metrics,
        "metric_blockers": engine_context.get("metric_blockers", {}),
        "allocation_gate": engine_context.get("allocation_gate", {
            "metric_gates_passed": False, "executable_allocation_produced": bool(allocations),
            "allocation_count": len(allocations),
            "note": "No production allocation gate details were available.",
        }),
        "allocations": allocations,
        "unallocated_budget_usd": output_row.get("unallocated_budget_usd"),
        "creative_metadata": creative,
        "creative_analyses": creative_analyses[:10],
        "existing_comparisons": comparisons,
        "evidence_references": context_refs,
        "completed_comparison_ids": engine_context.get("completed_comparison_ids", []),
    }
    # Stable, explicit truncation guarantees the provider receives a bounded prompt.
    result["eligible_candidates"] = result["eligible_candidates"][:30]
    result["deterministic_metrics"] = sorted(
        result["deterministic_metrics"],
        key=lambda item: (str(item.get("ad_variant_id")), str((item.get("scope") or {}).get("scope_id"))),
    )[:40]
    result["allocations"] = sorted(result["allocations"], key=lambda item: (str(item.get("ad_variant_id")), str(item.get("allocation_usd"))))[:40]
    result["creative_metadata"] = result["creative_metadata"][:20]
    result["creative_analyses"] = result["creative_analyses"][:10]
    result["existing_comparisons"] = result["existing_comparisons"][:20]
    truncated = {
        "eligible_candidates": max(0, len(engine_context.get("eligible_candidates", [])) - len(result["eligible_candidates"])),
        "deterministic_metrics": max(0, len(metrics) - len(result["deterministic_metrics"])),
        "allocations": max(0, len(allocations) - len(result["allocations"])),
        "creative_metadata": max(0, len(creative) - len(result["creative_metadata"])),
        "creative_analyses": max(0, len(engine_context.get("creative_analyses", [])) - len(result["creative_analyses"])),
        "existing_comparisons": max(0, len(comparisons) - len(result["existing_comparisons"])),
        "evidence_references": max(0, len(refs) - len(result["evidence_references"])),
    }
    if any(truncated.values()):
        result["truncated_item_counts"] = truncated
    if len(json.dumps(result, ensure_ascii=False, sort_keys=True)) > MAX_CONTEXT_CHARS:
        result["campaign_brief"] = _clip(result["campaign_brief"], 1000)
    trim_fields = (
        ("evidence_references", 10), ("existing_comparisons", 0), ("creative_metadata", 0),
        ("creative_analyses", 0),
        ("deterministic_metrics", 1), ("allocations", 1), ("eligible_candidates", 1),
    )
    for field, minimum in trim_fields:
        while len(json.dumps(result, ensure_ascii=False, sort_keys=True)) > MAX_CONTEXT_CHARS and len(result[field]) > minimum:
            result[field].pop()
            if "truncated_item_counts" not in result:
                result["truncated_item_counts"] = {}
            result["truncated_item_counts"][field] = result["truncated_item_counts"].get(field, 0) + 1
    while len(json.dumps(result, ensure_ascii=False, sort_keys=True)) > MAX_CONTEXT_CHARS and result["campaign_brief"]:
        result["campaign_brief"] = result["campaign_brief"][: len(result["campaign_brief"]) // 2]
    while len(json.dumps(result, ensure_ascii=False, sort_keys=True)) > MAX_CONTEXT_CHARS and result["request"]["request_text"]:
        result["request"]["request_text"] = result["request"]["request_text"][: len(result["request"]["request_text"]) // 2]
    if len(json.dumps(result, ensure_ascii=False, sort_keys=True)) > MAX_CONTEXT_CHARS:
        raise ValueError("reasoning context exceeds its hard size limit after deterministic truncation")
    return result


def _plain_number(value: Any) -> Any:
    if value in (None, ""):
        return None
    try:
        number = Decimal(str(value))
        if number.is_finite():
            return str(number)
    except Exception:
        pass
    return None


def _clip(value: Any, limit: int) -> str:
    return str(value)[:limit]
