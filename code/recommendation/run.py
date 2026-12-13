from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import Counter
from decimal import Decimal
from pathlib import Path

from .engine import RecommendationEngine
from .output import write_output
from llm.context import build_reasoning_context
from llm.creative import CreativeAnalysisService
from llm.creative_media import CreativeAnalysisCache
from llm.pipeline import LLMReasoningPipeline, enrich_output_row
from llm.provider import provider_from_env


def read_requests(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def run(root: Path, source: str, output: Path, *, llm_enabled: bool = False,
        llm_model: str | None = None, llm_timeout: float = 30, llm_retries: int = 2,
        llm_provider=None, creative_analysis_enabled: bool = False,
        creative_cache_path: Path | None = None, max_images_per_request: int = 2,
        max_videos_per_request: int = 1, max_frames_per_video: int = 4,
        max_media_file_mb: int = 20, max_media_width: int = 1280,
        max_media_height: int = 720, max_creative_provider_calls: int = 20,
        ffmpeg: str | None = None,
        ffprobe: str | None = None) -> dict:
    if creative_analysis_enabled and not llm_enabled:
        raise ValueError("creative analysis requires --llm-enabled")
    input_path = root / "dataset" / ("sample_marketing_requests.csv" if source == "sample" else "marketing_requests.csv")
    requests = read_requests(input_path)
    engine = RecommendationEngine(root)
    pipeline = None
    provider = None
    llm_summary = None
    creative_service = None
    if llm_enabled:
        provider = llm_provider or provider_from_env(model=llm_model, timeout=llm_timeout, retries=llm_retries)
        pipeline = LLMReasoningPipeline(provider)
        llm_summary = {
            "enabled": True,
            "provider_status": "available" if provider.available else "disabled_or_unavailable",
            "provider_model": getattr(provider, "model", "unknown"),
            "requests_processed": 0,
            "requests_attempted": 0,
            "successful_responses": 0,
            "schema_failures": 0,
            "evidence_validation_failures": 0,
            "provider_errors": 0,
            "fallback_responses": 0,
            "requests_with_recommendations": 0,
            "requests_with_experiment_proposals": 0,
            "request_failures": [],
        }
        if creative_analysis_enabled:
            creative_service = CreativeAnalysisService(
                dataset_root=root / "dataset", provider=provider,
                cache=CreativeAnalysisCache(creative_cache_path or root / "outputs" / "phase5b" / "creative_cache.sqlite3"),
                max_images_per_request=max_images_per_request,
                max_videos_per_request=max_videos_per_request,
                max_frames_per_video=max_frames_per_video,
                max_file_bytes=max(1, int(max_media_file_mb)) * 1_000_000,
                max_width=max_media_width, max_height=max_media_height,
                max_provider_calls_total=max_creative_provider_calls,
                ffmpeg=ffmpeg, ffprobe=ffprobe, timeout_seconds=max(1, int(llm_timeout)),
            )
            llm_summary["creative_analysis"] = {"enabled": True}
    rows, budgets = [], {}
    failures = 0
    primary_blocked = 0
    secondary_blocked = 0
    metrics_calculated = 0
    candidate_totals: Counter[str] = Counter()
    for request in requests:
        row, budget = engine.process(request)
        if pipeline is not None:
            llm_summary["requests_processed"] += 1
            try:
                if creative_service is not None:
                    engine_context = engine.last_reasoning_context
                    brief = engine_context.get("campaign_brief", {})
                    if isinstance(brief, dict):
                        brief = brief.get("text", "")
                    engine_context["creative_analyses"] = creative_service.analyze_candidates(
                        engine_context.get("eligible_candidates", []),
                        campaign_id=request.get("campaign_id", ""),
                        audience_context={"campaign_brief": brief,
                                          "request_text": request.get("request_text", "")},
                    )
                context = build_reasoning_context(request, row, engine.last_reasoning_context)
                outcome = pipeline.reason(context)
            except Exception as exc:
                outcome = None
                llm_summary["fallback_responses"] += 1
                llm_summary["request_failures"].append({
                    "case_id": request.get("case_id"),
                    "errors": [{"code": "reasoning_pipeline_error", "path": "pipeline", "message": str(exc)}],
                })
            if outcome is not None:
                llm_summary["requests_attempted"] += int(outcome.attempts > 0)
                llm_summary["schema_failures"] += outcome.schema_failures
                llm_summary["evidence_validation_failures"] += outcome.evidence_validation_failures
                llm_summary["provider_errors"] += outcome.provider_errors
                llm_summary["fallback_responses"] += int(outcome.fallback)
                if outcome.response is not None:
                    try:
                        row = enrich_output_row(row, outcome.response)
                        llm_summary["successful_responses"] += 1
                        llm_summary["requests_with_recommendations"] += bool(outcome.response.recommendations)
                        llm_summary["requests_with_experiment_proposals"] += bool(outcome.response.experiment_proposals)
                    except Exception as exc:
                        llm_summary["fallback_responses"] += 1
                        llm_summary["request_failures"].append({
                            "case_id": request.get("case_id"),
                            "errors": [{"code": "output_enrichment_error", "path": "output", "message": str(exc)}],
                        })
                if outcome.fallback:
                    llm_summary["request_failures"].append({
                        "case_id": request.get("case_id"),
                        "errors": list(outcome.errors) or [{"code": "fallback", "path": "provider", "message": outcome.fallback_reason or "LLM unavailable."}],
                        "fallback_reason": outcome.fallback_reason,
                    })
        rows.append(row)
        budgets[row["case_id"]] = budget
        candidate_totals.update(engine.candidate_diagnostics.get(row["case_id"], {}))
        decisions = json.loads(row["decision_metrics_json"])
        if "could not be processed safely" in row["rationale"]:
            failures += 1
        if decisions:
            for metric in decisions:
                primary_confirmed = metric["primary"]["status"] == "confirmed"
                primary_blocked += not primary_confirmed
                metrics_calculated += primary_confirmed
                secondary = metric.get("secondary")
                if secondary is not None:
                    secondary_confirmed = secondary["status"] == "confirmed"
                    secondary_blocked += not secondary_confirmed
                    metrics_calculated += secondary_confirmed
        else:
            # No candidate/placement produced a decision-metric tuple; count requested metric constraints as blocked.
            primary_blocked += 1
            secondary_blocked += bool(request.get("secondary_metric"))
    write_output(output, rows, budgets)
    summary = {"source": source, "requests": len(requests), "successful": len(requests) - failures,
            "failed": failures, "with_unallocated_budget": sum(Decimal(budgets[r["case_id"]]) > 0 and not json.loads(r["allocations_json"]) for r in rows),
            "primary_metrics_blocked": primary_blocked, "secondary_metrics_blocked": secondary_blocked,
            "metrics_calculated": metrics_calculated,
            "metrics_blocked": primary_blocked + secondary_blocked,
            "candidate_diagnostics": dict(sorted(candidate_totals.items())), "path": str(output)}
    if llm_summary is not None:
        if creative_service is not None:
            llm_summary["creative_analysis"] = {
                "enabled": True,
                "provider_status": "available" if provider.available and callable(getattr(provider, "generate_multimodal", None)) else "disabled_or_unsupported",
                **creative_service.stats.to_dict(),
            }
        summary["llm"] = llm_summary
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the conservative deterministic recommendation MVP")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--source", choices=("sample", "scored"), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary", type=Path,
                        help="Optional machine-readable JSON execution summary path.")
    parser.add_argument("--llm-enabled", action="store_true", help="Opt in to evidence-grounded LLM reasoning.")
    parser.add_argument("--llm-model", help="Model name for the OpenAI-compatible provider.")
    parser.add_argument("--llm-timeout", type=float, default=30, help="Provider timeout in seconds (default: 30).")
    parser.add_argument("--llm-retries", type=int, default=2, help="Provider retries for transient errors (default: 2).")
    parser.add_argument("--creative-analysis-enabled", action="store_true", help="Opt in to bounded JPG/MP4 analysis for eligible ads; requires --llm-enabled.")
    parser.add_argument("--creative-cache", type=Path, help="SQLite creative analysis cache path.")
    parser.add_argument("--max-images-per-request", type=int, default=2)
    parser.add_argument("--max-videos-per-request", type=int, default=1)
    parser.add_argument("--max-frames-per-video", type=int, default=4)
    parser.add_argument("--max-media-file-mb", type=int, default=20)
    parser.add_argument("--max-media-width", type=int, default=1280)
    parser.add_argument("--max-media-height", type=int, default=720)
    parser.add_argument("--max-creative-provider-calls", type=int, default=20,
                        help="Maximum total multimodal provider calls across this run (default: 20).")
    parser.add_argument("--ffmpeg", help="Optional explicit FFmpeg executable path.")
    parser.add_argument("--ffprobe", help="Optional explicit ffprobe executable path.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    default_name = "sample_output.csv" if args.source == "sample" else "output.csv"
    output = args.output or args.root / "outputs" / "phase3_mvp" / default_name
    summary = run(args.root, args.source, output, llm_enabled=args.llm_enabled,
                  llm_model=args.llm_model, llm_timeout=args.llm_timeout, llm_retries=args.llm_retries,
                  creative_analysis_enabled=args.creative_analysis_enabled,
                  creative_cache_path=args.creative_cache,
                  max_images_per_request=args.max_images_per_request,
                  max_videos_per_request=args.max_videos_per_request,
                  max_frames_per_video=args.max_frames_per_video,
                  max_media_file_mb=args.max_media_file_mb,
                  max_media_width=args.max_media_width, max_media_height=args.max_media_height,
                  max_creative_provider_calls=args.max_creative_provider_calls,
                  ffmpeg=args.ffmpeg, ffprobe=args.ffprobe)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
