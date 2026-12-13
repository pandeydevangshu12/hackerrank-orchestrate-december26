from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from llm.creative import CreativeAnalysisService
from llm.creative_media import CreativeAnalysisCache, FFmpegFrameExtractor, MediaDependencyError
from llm.context import build_reasoning_context
from llm.pipeline import LLMReasoningPipeline
from llm.provider import MockProvider
from llm.schemas import LLMResponse
from llm.validation import validate_response


def visual_response(*, timestamps=()):
    return json.dumps({
        "observations": [{"text": "A product package is centered in the frame.", "kind": "observable",
                          "timestamps": list(timestamps)}],
        "strengths": [{"text": "The package is visually prominent.", "kind": "observable",
                       "timestamps": list(timestamps)}],
        "weaknesses": [],
        "cta_analysis": {"visibility": "visible", "wording": "Learn more", "assessment": "A button is visible.",
                          "kind": "observable", "timestamps": list(timestamps)},
        "audience_fit": {"assessment": "plausible", "rationale": "The visual style may fit the stated audience."},
        "improvement_suggestions": [{"suggestion": "Test a larger CTA treatment.", "basis": "hypothesis",
                                      "timestamps": []}],
        "limitations": ["Text legibility should be checked manually."],
    })


def make_jpeg(path: Path, color=(80, 120, 160)) -> None:
    image = Image.new("RGB", (64, 48), color)
    ImageDraw.Draw(image).rectangle((5, 5, 28, 30), fill=(230, 210, 40))
    image.save(path, "JPEG")


def candidate(path="creative/ad_1.jpg", **updates):
    value = {"candidate_id": "ad_1", "ad_id": "ad_1", "campaign_id": "campaign_01",
             "ad_source": "campaign", "media_path": path,
             "eligible_scope": {"audience": "new customers"}, "scope_id": "scope_1"}
    value.update(updates)
    return value


def service(tmp_path, provider, **kwargs):
    dataset = tmp_path / "dataset"
    (dataset / "creative").mkdir(parents=True, exist_ok=True)
    return CreativeAnalysisService(dataset, provider, CreativeAnalysisCache(tmp_path / "cache.sqlite3"), **kwargs)


def reasoning_response():
    return json.dumps({
        "request_interpretation": {"summary": "Use the supplied request constraints.", "objective": "reach",
                                    "constraints": [], "status": "understood"},
        "decision_summary": {"status": "abstained", "summary": "Keep the deterministic result."},
        "recommendations": [], "comparisons": [], "creative_recommendations": [],
        "experiment_proposals": [], "limitations": ["No confirmed metric is available."],
        "supporting_evidence_refs": [], "rationale": "No performance claim is made.",
    })


def test_valid_jpg_analysis_is_bound_to_actual_ad_and_campaign(tmp_path):
    root = tmp_path / "dataset"
    (root / "creative").mkdir(parents=True)
    make_jpeg(root / "creative/ad_1.jpg")
    provider = MockProvider([visual_response()])
    result = CreativeAnalysisService(root, provider, CreativeAnalysisCache(tmp_path / "cache.sqlite3")).analyze_candidates(
        [candidate()], campaign_id="campaign_01")
    assert result[0]["analysis_status"] == "analyzed"
    assert (result[0]["ad_id"], result[0]["campaign_id"], result[0]["asset_reference"]) == (
        "ad_1", "campaign_01", "creative/ad_1.jpg")
    assert result[0]["sampled_timestamps"] == []
    assert len(provider.multimodal_calls) == 1


@pytest.mark.parametrize("path,reason", [("creative/missing.jpg", "missing"), ("creative/broken.jpg", "corrupt")])
def test_missing_or_corrupt_image_falls_back_without_fabricating(tmp_path, path, reason):
    root = tmp_path / "dataset"
    (root / "creative").mkdir(parents=True)
    if reason == "corrupt":
        (root / path).write_bytes(b"not a jpeg")
    provider = MockProvider([visual_response()])
    result = CreativeAnalysisService(root, provider, CreativeAnalysisCache(tmp_path / "cache.sqlite3")).analyze_candidates(
        [candidate(path)], campaign_id="campaign_01")
    assert result[0]["analysis_status"] == "unavailable"
    assert result[0]["observations"] == []
    assert reason in " ".join(result[0]["limitations"]).casefold()
    assert not provider.multimodal_calls


def test_video_extraction_uses_deterministic_timestamps_and_frame_cap(tmp_path, monkeypatch):
    import llm.creative_media as media
    video = tmp_path / "short.mp4"
    video.write_bytes(b"video bytes")
    calls = []

    class Result:
        stdout = json.dumps({"format": {"duration": "8"}, "streams": [{"codec_type": "video", "width": 640, "height": 360}]})

    def fake_run(command, **_kwargs):
        calls.append(command)
        if command[0] == "ffprobe":
            return Result()
        timestamp = float(command[command.index("-ss") + 1])
        frame = Image.new("RGB", (64, 48), (int(timestamp * 20) % 255, 30, 70))
        draw = ImageDraw.Draw(frame)
        draw.rectangle((int(timestamp) % 40, 2, int(timestamp) % 40 + 8, 40), fill=(250, 250, 250))
        frame.save(command[-1], "JPEG")
        return Result()

    monkeypatch.setattr(media.shutil, "which", lambda executable: executable)
    monkeypatch.setattr(media.subprocess, "run", fake_run)
    extractor = FFmpegFrameExtractor(ffmpeg="ffmpeg", ffprobe="ffprobe", max_frames=3)
    assert extractor.planned_timestamps(8) == [0.0, 4.0, 7.992]
    metadata, frames = extractor.extract(video)
    assert metadata["duration"] == 8
    assert len(frames) <= 3 and len(frames) > 0
    assert [frame.timestamp for frame in frames] == sorted(frame.timestamp for frame in frames)
    assert sum(command[0] == "ffmpeg" for command in calls) <= 3


def test_video_analysis_cites_only_sampled_timestamps(tmp_path, monkeypatch):
    import llm.creative as creative
    from llm.creative_media import VideoFrame
    root = tmp_path / "dataset"
    (root / "creative").mkdir(parents=True)
    (root / "creative/ad_1.mp4").write_bytes(b"valid enough for mocked extractor")
    frames = [VideoFrame(0.0, "00:00:00.000", b"frame0"), VideoFrame(2.0, "00:00:02.000", b"frame2")]

    class Extractor:
        def __init__(self, **_kwargs): pass
        def extract(self, _path): return ({"duration": 2}, frames)

    monkeypatch.setattr(creative, "FFmpegFrameExtractor", Extractor)
    provider = MockProvider([visual_response(timestamps=[frame.timestamp for frame in frames])])
    item = candidate("creative/ad_1.mp4")
    result = CreativeAnalysisService(root, provider, CreativeAnalysisCache(tmp_path / "cache.sqlite3")).analyze_candidates(
        [item], campaign_id="campaign_01")
    assert result[0]["analysis_status"] == "analyzed"
    assert result[0]["sampled_timestamps"] == ["00:00:00.000", "00:00:02.000"]
    assert "Audio was not analyzed" in " ".join(result[0]["limitations"])


def test_empty_or_invalid_video_falls_back(tmp_path, monkeypatch):
    import llm.creative_media as media
    video = tmp_path / "empty.mp4"
    video.write_bytes(b"x")
    monkeypatch.setattr(media.shutil, "which", lambda _name: "ffmpeg")

    class Result:
        stdout = json.dumps({"format": {"duration": "0"}, "streams": []})

    monkeypatch.setattr(media.subprocess, "run", lambda *_args, **_kwargs: Result())
    with pytest.raises(media.CreativeAssetError, match="empty"):
        FFmpegFrameExtractor(ffmpeg="ffmpeg", ffprobe="ffprobe").extract(video)


def test_missing_ffmpeg_returns_clear_dependency_error(tmp_path, monkeypatch):
    import llm.creative_media as media
    video = tmp_path / "sample.mp4"
    video.write_bytes(b"x")
    monkeypatch.setattr(media.shutil, "which", lambda _name: None)
    with pytest.raises(MediaDependencyError, match="FFmpeg and ffprobe"):
        FFmpegFrameExtractor().extract(video)


def test_invalid_structured_response_is_unavailable_after_repair(tmp_path):
    root = tmp_path / "dataset"
    (root / "creative").mkdir(parents=True)
    make_jpeg(root / "creative/ad_1.jpg")
    provider = MockProvider(["not json", "still not json"])
    result = CreativeAnalysisService(root, provider, CreativeAnalysisCache(tmp_path / "cache.sqlite3")).analyze_candidates(
        [candidate()], campaign_id="campaign_01")
    assert result[0]["analysis_status"] == "unavailable"
    assert "Invalid creative response" in result[0]["limitations"][0]
    assert len(provider.multimodal_calls) == 2


def test_provider_timeout_falls_back_without_analysis(tmp_path):
    root = tmp_path / "dataset"
    (root / "creative").mkdir(parents=True)
    make_jpeg(root / "creative/ad_1.jpg")
    provider = MockProvider([TimeoutError("provider timed out")])
    result = CreativeAnalysisService(root, provider, CreativeAnalysisCache(tmp_path / "cache.sqlite3")).analyze_candidates(
        [candidate()], campaign_id="campaign_01")
    assert result[0]["analysis_status"] == "unavailable"
    assert "provider: TimeoutError" in result[0]["limitations"][0]


def test_cache_hit_and_asset_change_invalidation(tmp_path):
    root = tmp_path / "dataset"
    (root / "creative").mkdir(parents=True)
    asset = root / "creative/ad_1.jpg"
    make_jpeg(asset)
    provider = MockProvider([visual_response(), visual_response()])
    cache = CreativeAnalysisCache(tmp_path / "cache.sqlite3")
    first_service = CreativeAnalysisService(root, provider, cache)
    first = first_service.analyze_candidates([candidate()], campaign_id="campaign_01")
    second_service = CreativeAnalysisService(root, provider, cache)
    second = second_service.analyze_candidates([candidate()], campaign_id="campaign_01")
    assert first[0]["analysis_status"] == second[0]["analysis_status"] == "analyzed"
    assert second[0]["cache_hit"] is True
    assert len(provider.multimodal_calls) == 1
    make_jpeg(asset, color=(20, 90, 210))
    third_service = CreativeAnalysisService(root, provider, cache)
    third = third_service.analyze_candidates([candidate()], campaign_id="campaign_01")
    assert third[0]["analysis_status"] == "analyzed"
    assert third[0]["cache_hit"] is False
    assert len(provider.multimodal_calls) == 2


@pytest.mark.parametrize("updates", [
    {"ad_id": "ad_other"}, {"campaign_id": "campaign_other"}, {"ad_source": "segment"},
])
def test_incorrect_creative_mapping_and_ineligible_source_are_unavailable(tmp_path, updates):
    root = tmp_path / "dataset"
    (root / "creative").mkdir(parents=True)
    make_jpeg(root / "creative/ad_1.jpg")
    provider = MockProvider([visual_response()])
    result = CreativeAnalysisService(root, provider, CreativeAnalysisCache(tmp_path / "cache.sqlite3")).analyze_candidates(
        [candidate(**updates)], campaign_id="campaign_01")
    assert result[0]["analysis_status"] == "unavailable"
    assert "linkage" in result[0]["limitations"][0]
    assert result[0]["ad_id"] == updates.get("ad_id", "ad_1")
    assert result[0]["campaign_id"] == updates.get("campaign_id", "campaign_01")
    assert not provider.multimodal_calls


def test_creative_observation_cannot_confirm_performance_or_ineligible_ad(tmp_path):
    root = tmp_path / "dataset"
    (root / "creative").mkdir(parents=True)
    make_jpeg(root / "creative/ad_1.jpg")
    provider = MockProvider([visual_response()])
    analysis = CreativeAnalysisService(root, provider, CreativeAnalysisCache(tmp_path / "cache.sqlite3")).analyze_candidates(
        [candidate()], campaign_id="campaign_01")[0]
    response = LLMResponse.parse(json.dumps({
        "request_interpretation": {"summary": "Use the stated constraints.", "objective": "reach",
                                    "constraints": [], "status": "understood"},
        "decision_summary": {"status": "abstained", "summary": "Keep the deterministic result."},
        "recommendations": [], "comparisons": [],
        "creative_recommendations": [{"candidate_id": "ad_1", "element": "CTA",
            "suggestion": "The visual is confirmed to improve CTR.", "evidence_refs": [analysis["creative_id"]],
            "evidence_strength": "confirmed", "limitations": []}],
        "experiment_proposals": [], "limitations": [], "supporting_evidence_refs": [], "rationale": "No change.",
    }))
    context = {"request": {"request_id": "case_1", "campaign_id": "campaign_01"},
        "eligible_candidates": [{"candidate_id": "ad_1"}], "deterministic_metrics": [], "metric_blockers": {},
        "allocations": [], "unallocated_budget_usd": "0", "evidence_references": [
            {"source_id": analysis["creative_id"], "request_id": "case_1", "status": "qualitative_only",
             "kind": "creative_analysis", "ad_id": "ad_1", "campaign_id": "campaign_01"}],
        "creative_analyses": [analysis], "completed_comparison_ids": []}
    codes = {issue.code for issue in validate_response(response, context)}
    assert "creative_is_not_performance_evidence" in codes
    assert "unsupported_confirmed_creative_claim" in codes
    response.creative_recommendations[0]["candidate_id"] = "ad_999"
    codes = {issue.code for issue in validate_response(response, context)}
    assert "ineligible_candidate" in codes


def test_phase5a_pipeline_receives_qualitative_creative_reference(tmp_path):
    root = tmp_path / "dataset"
    (root / "creative").mkdir(parents=True)
    make_jpeg(root / "creative/ad_1.jpg")
    analysis = CreativeAnalysisService(root, MockProvider([visual_response()]),
        CreativeAnalysisCache(tmp_path / "cache.sqlite3")).analyze_candidates(
            [candidate()], campaign_id="campaign_01")[0]
    request = {"case_id": "case_1", "campaign_id": "campaign_01", "objective": "reach",
               "budget_usd": "10", "as_of": "2026-12-01", "question": "Review the ad creative."}
    row = {"evidence_refs_json": '[{"source_id":"case_1","detail":"Request."}]',
           "decision_metrics_json": "[]", "allocations_json": "[]", "creative_recommendations_json": "[]",
           "comparisons_json": "[]", "unallocated_budget_usd": "10"}
    context = build_reasoning_context(request, row, {
        "eligible_candidates": [{"candidate_id": "ad_1"}], "creative_analyses": [analysis],
        "campaign_brief": "Visual analysis is qualitative.",
        "allocation_gate": {"executable_allocation_produced": False},
    })
    creative_ref = context["evidence_references"][-1]
    assert creative_ref["source_id"] == analysis["creative_id"]
    assert creative_ref["status"] == "qualitative_only"
    assert creative_ref["kind"] == "creative_analysis"
    value = json.loads(reasoning_response())
    value["creative_recommendations"] = [{"candidate_id": "ad_1", "element": "CTA",
        "suggestion": "Test a more prominent call-to-action as a hypothesis.",
        "evidence_refs": [analysis["creative_id"]], "evidence_strength": "hypothesis",
        "limitations": ["This is a creative hypothesis, not a performance result."]}]
    outcome = LLMReasoningPipeline(MockProvider([json.dumps(value)])).reason(context)
    assert outcome.response is not None
    assert outcome.response.creative_recommendations[0]["evidence_refs"] == [analysis["creative_id"]]


def test_cli_creative_opt_in_preserves_production_columns_and_reports_no_candidate_asset_calls(tmp_path, monkeypatch):
    import csv
    import recommendation.run as runner
    from recommendation.engine import RecommendationEngine
    from recommendation.output import OUTPUT_COLUMNS

    root = Path(__file__).resolve().parents[2]
    with (root / "dataset" / "sample_marketing_requests.csv").open(encoding="utf-8-sig", newline="") as stream:
        request = next(csv.DictReader(stream))
    monkeypatch.setattr(runner, "read_requests", lambda _path: [request])
    provider = MockProvider([reasoning_response()])
    output_path = tmp_path / "creative_enabled.csv"
    summary = runner.run(root, "sample", output_path, llm_enabled=True, llm_provider=provider,
                         creative_analysis_enabled=True, creative_cache_path=tmp_path / "cli-cache.sqlite3")
    with output_path.open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert list(row) == OUTPUT_COLUMNS
    assert summary["llm"]["creative_analysis"]["enabled"] is True
    # Current source limits do not yield production-eligible ads. The service must not
    # bypass the deterministic screen to obtain an image call.
    assert summary["llm"]["creative_analysis"]["assets_considered"] == 0
    assert not provider.multimodal_calls
    assert row["allocations_json"] == "[]"


def test_limits_reject_invalid_dimensions_and_negative_caps(tmp_path):
    provider = MockProvider([])
    with pytest.raises(ValueError, match="media and provider call limits"):
        service(tmp_path, provider, max_images_per_request=-1)
    with pytest.raises(ValueError, match="limits must be positive"):
        service(tmp_path, provider, max_width=0)


def test_total_provider_call_budget_stops_paid_analysis(tmp_path):
    root = tmp_path / "dataset"
    (root / "creative").mkdir(parents=True)
    make_jpeg(root / "creative/ad_1.jpg")
    provider = MockProvider([visual_response()])
    result = CreativeAnalysisService(root, provider, CreativeAnalysisCache(tmp_path / "cache.sqlite3"),
                                     max_provider_calls_total=0).analyze_candidates(
        [candidate()], campaign_id="campaign_01")
    assert result[0]["analysis_status"] == "unavailable"
    assert "provider call limit" in result[0]["limitations"][0]
    assert not provider.multimodal_calls
