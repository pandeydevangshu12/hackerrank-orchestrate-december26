from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .creative_media import (CreativeAnalysisCache, CreativeAssetError, FFmpegFrameExtractor,
                             asset_paths, prepare_jpeg, resolve_asset,
                             sha256_file)
from .creative_schema import (CREATIVE_ANALYSIS_VERSION, CREATIVE_SCHEMA_VERSION,
                              CreativeAssetResponse, CreativeSchemaError)


CREATIVE_PROMPT_VERSION = "visual-analysis-prompt-v1"
CREATIVE_SYSTEM_PROMPT = """You analyze visual advertising creative. Describe only what is observable in the supplied image or the sampled video frames. Clearly distinguish observable facts from subjective interpretations. Do not predict CTR, conversions, sales, revenue, ROI, or performance. Do not claim causality. An improvement suggestion is a testable creative hypothesis, not a result. For video, cite only the supplied sampled timestamps and state that observations are based on those frames, not every frame. Audio is not provided; never describe speech or music. Use the campaign brief only for a qualified, explicitly subjective audience-fit interpretation. Return strict JSON matching the supplied schema, with no extra keys or prose."""


@dataclass
class CreativeAnalysisStats:
    assets_considered: int = 0
    assets_analyzed: int = 0
    cache_hits: int = 0
    provider_calls: int = 0
    unavailable: int = 0
    provider_errors: int = 0
    limit_skips: int = 0
    requests_with_analyses: int = 0

    def to_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


@dataclass
class CreativeAnalysisService:
    dataset_root: Path
    provider: Any
    cache: CreativeAnalysisCache
    max_images_per_request: int = 2
    max_videos_per_request: int = 1
    max_frames_per_video: int = 4
    max_file_bytes: int = 20_000_000
    max_width: int = 1280
    max_height: int = 720
    max_provider_calls_total: int = 20
    ffmpeg: str | None = None
    ffprobe: str | None = None
    timeout_seconds: int = 30
    stats: CreativeAnalysisStats = field(default_factory=CreativeAnalysisStats)

    def __post_init__(self) -> None:
        if (self.max_images_per_request < 0 or self.max_videos_per_request < 0
                or self.max_provider_calls_total < 0):
            raise ValueError("media and provider call limits must be zero or greater")
        if self.max_frames_per_video < 1:
            raise ValueError("max_frames_per_video must be at least one")
        if min(self.max_file_bytes, self.max_width, self.max_height, self.timeout_seconds) < 1:
            raise ValueError("media byte, dimension, and timeout limits must be positive")

    def analyze_candidates(self, candidates: list[dict[str, Any]], *, campaign_id: str,
                           audience_context: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        counts = {"image": 0, "video": 0}
        counted_paths: set[tuple[str, str]] = set()
        cache_payloads: dict[str, tuple[dict[str, Any] | None, list[str], bool, str | None]] = {}
        for candidate in sorted(candidates, key=lambda item: (str(item.get("candidate_id")), str(item.get("scope_id")))):
            ad_id = candidate.get("candidate_id")
            media_path = candidate.get("media_path")
            ad_paths = asset_paths(media_path)
            candidate_ad_id = candidate.get("ad_id") if isinstance(candidate.get("ad_id"), str) else ad_id
            candidate_campaign_id = (candidate.get("campaign_id")
                                     if isinstance(candidate.get("campaign_id"), str) else campaign_id)
            if not ad_paths:
                results.append(self._unavailable(f"{candidate_campaign_id}:{candidate_ad_id}:asset_00",
                                                  candidate_ad_id, candidate_campaign_id,
                                                  "unknown", "", "Advertisement has no explicit media_path."))
                self.stats.assets_considered += 1
                self.stats.unavailable += 1
                continue
            for index, asset_ref in enumerate(ad_paths, start=1):
                extension = Path(asset_ref).suffix.casefold()
                media_type = "image" if extension in {".jpg", ".jpeg"} else "video" if extension == ".mp4" else "unsupported"
                self.stats.assets_considered += 1
                creative_id = f"{candidate_campaign_id}:{candidate_ad_id}:asset_{index:02d}"
                association_valid = (
                    isinstance(ad_id, str) and ad_id == candidate.get("ad_id")
                    and candidate.get("campaign_id") == campaign_id
                    and candidate.get("ad_source") == "campaign"
                )
                if not association_valid:
                    results.append(self._unavailable(creative_id, candidate_ad_id, candidate_campaign_id, media_type, asset_ref,
                                                     "Creative asset linkage does not match an eligible campaign ad."))
                    self.stats.unavailable += 1
                    continue
                if media_type == "unsupported":
                    results.append(self._unavailable(creative_id, ad_id, campaign_id, media_type, asset_ref,
                                                     "This media type is not supported for creative analysis."))
                    self.stats.unavailable += 1
                    continue
                count_key = (media_type, asset_ref)
                max_allowed = self.max_images_per_request if media_type == "image" else self.max_videos_per_request
                if count_key not in counted_paths:
                    if counts[media_type] >= max_allowed:
                        results.append(self._unavailable(creative_id, ad_id, campaign_id, media_type, asset_ref,
                                                         f"Per-request {media_type} analysis limit reached."))
                        self.stats.unavailable += 1
                        self.stats.limit_skips += 1
                        continue
                    counts[media_type] += 1
                    counted_paths.add(count_key)
                resolved = None
                try:
                    resolved = resolve_asset(self.dataset_root, asset_ref)
                    if not self.provider.available:
                        raise CreativeAssetError(getattr(self.provider, "reason", "Multimodal provider is unavailable."))
                    visual, timestamps, cache_hit, error = self._analyze_asset(
                        resolved, asset_ref, media_type, campaign_id, ad_id, candidate, audience_context,
                        cache_payloads,
                    )
                    if error:
                        if error.startswith("provider:"):
                            self.stats.provider_errors += 1
                        if error.startswith("limit:"):
                            self.stats.limit_skips += 1
                        results.append(self._unavailable(creative_id, ad_id, campaign_id, media_type, asset_ref, error))
                        self.stats.unavailable += 1
                        continue
                    assert visual is not None
                    analysis = self._bind_identity(creative_id, ad_id, campaign_id, media_type, asset_ref,
                                                   visual, timestamps, cache_hit)
                    results.append(analysis)
                    self.stats.assets_analyzed += 1
                    self.stats.cache_hits += int(cache_hit)
                except (CreativeAssetError, OSError, ValueError) as exc:
                    results.append(self._unavailable(creative_id, ad_id, campaign_id, media_type, asset_ref,
                                                     f"{type(exc).__name__}: {exc}"))
                    self.stats.unavailable += 1
        if any(item["analysis_status"] == "analyzed" for item in results):
            self.stats.requests_with_analyses += 1
        return results

    def _analyze_asset(self, path: Path, asset_ref: str, media_type: str, campaign_id: str, ad_id: str,
                       candidate: dict[str, Any], audience_context: dict[str, Any] | None,
                       request_payloads: dict[str, tuple[dict[str, Any] | None, list[str], bool, str | None]]
                       ) -> tuple[dict[str, Any] | None, list[str], bool, str | None]:
        if media_type == "image":
            asset_hash = sha256_file(path, self.max_file_bytes)
            config = self._config(media_type)
            frames: list[dict[str, str]] | None = None
            timestamps: list[str] = []
        else:
            asset_hash = sha256_file(path, self.max_file_bytes)
            config = self._config(media_type)
            frames = None
            timestamps = []
        target = candidate.get("eligible_scope", {})
        brief = (audience_context or {}).get("campaign_brief", "")
        ad_context = {"campaign_id": campaign_id, "target_scope": target, "campaign_brief": str(brief)[:1600]}
        cache_key = self.cache.key(
            asset_sha256=asset_hash, model=str(getattr(self.provider, "model", "unknown")),
            analysis_version=CREATIVE_ANALYSIS_VERSION, schema_version=CREATIVE_SCHEMA_VERSION,
            config=config, prompt_version=CREATIVE_PROMPT_VERSION, ad_context=ad_context,
        )
        if cache_key in request_payloads:
            visual, times, hit, error = request_payloads[cache_key]
            return visual, list(times), True if visual is not None else hit, error
        cached = self.cache.get(cache_key)
        if cached is not None:
            timestamps = list(cached.get("sampled_timestamps", []))
            payload = cached.get("analysis")
            try:
                if not isinstance(payload, dict):
                    raise CreativeSchemaError("cached analysis is not an object")
                validated = CreativeAssetResponse.parse(
                    json.dumps(payload, ensure_ascii=False, allow_nan=False),
                    media_type=media_type, valid_timestamps=tuple(timestamps),
                ).to_dict()
                request_payloads[cache_key] = (validated, timestamps, True, None)
                return validated, timestamps, True, None
            except (CreativeSchemaError, TypeError, ValueError):
                self.cache.delete(cache_key)
        if self.stats.provider_calls >= self.max_provider_calls_total:
            error = "limit: total multimodal provider call limit reached for this run."
            request_payloads[cache_key] = (None, timestamps, False, error)
            return None, timestamps, False, error
        if media_type == "image":
            _, image_bytes = prepare_jpeg(path, max_bytes=self.max_file_bytes,
                                          max_width=self.max_width, max_height=self.max_height)
            frames = [{"timestamp": "", "mime_type": "image/jpeg",
                       "data_base64": base64.b64encode(image_bytes).decode("ascii")}]
        else:
            extractor = FFmpegFrameExtractor(
                ffmpeg=self.ffmpeg, ffprobe=self.ffprobe, max_frames=self.max_frames_per_video,
                max_file_bytes=self.max_file_bytes, max_width=self.max_width, max_height=self.max_height,
                timeout_seconds=self.timeout_seconds,
            )
            _, extracted = extractor.extract(path)
            timestamps = [frame.timestamp for frame in extracted]
            frames = [{"timestamp": frame.timestamp, "mime_type": "image/jpeg",
                       "data_base64": base64.b64encode(frame.jpeg_bytes).decode("ascii")} for frame in extracted]
        if not callable(getattr(self.provider, "generate_multimodal", None)):
            error = "Multimodal provider unavailable: adapter does not support image input."
            request_payloads[cache_key] = (None, timestamps, False, error)
            return None, timestamps, False, error
        prompt = {
            "task": "Inspect the supplied creative frames and return the visual observation schema.",
            "media_type": media_type,
            "focus_areas": (["main subject", "product/service visibility", "main message", "CTA presence and wording",
                             "text legibility", "visual hierarchy", "composition", "branding visibility",
                             "subjective audience suitability", "potential visual strengths", "potential visual weaknesses"]
                            if media_type == "image" else
                            ["opening hook", "product visibility", "scene progression", "message consistency",
                             "CTA visibility and timing", "closing frame", "visual continuity"]),
            "campaign_id": campaign_id,
            "target_scope": target,
            "campaign_brief": str(brief)[:1600],
            "sampled_timestamps": timestamps,
            "frame_order": "Images are supplied in listed order; for video, associate each image with its timestamp.",
            "schema": _creative_schema_description(),
        }
        raw = None
        last_error = ""
        for attempt in range(2):
            if self.stats.provider_calls >= self.max_provider_calls_total:
                error = "limit: total multimodal provider call limit reached for this run."
                request_payloads[cache_key] = (None, timestamps, False, error)
                return None, timestamps, False, error
            if attempt:
                prompt["repair_errors"] = [last_error]
                prompt["repair_instruction"] = "Return corrected strict JSON; remove every unsupported claim and timestamp."
            try:
                self.stats.provider_calls += 1
                raw = self.provider.generate_multimodal(
                    CREATIVE_SYSTEM_PROMPT,
                    json.dumps(prompt, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                    frames,
                )
            except Exception as exc:
                error = f"provider: {type(exc).__name__}: {exc}"
                request_payloads[cache_key] = (None, timestamps, False, error)
                return None, timestamps, False, error
            try:
                parsed = CreativeAssetResponse.parse(raw, media_type=media_type,
                                                     valid_timestamps=tuple(timestamps))
                visual = parsed.to_dict()
                self.cache.put(cache_key, {"analysis": visual, "sampled_timestamps": timestamps})
                request_payloads[cache_key] = (visual, timestamps, False, None)
                return visual, timestamps, False, None
            except CreativeSchemaError as exc:
                last_error = str(exc)
        error = f"Invalid creative response after repair retry: {last_error}"
        request_payloads[cache_key] = (None, timestamps, False, error)
        return None, timestamps, False, error

    def _config(self, media_type: str) -> dict[str, Any]:
        return {"media_type": media_type, "max_file_bytes": self.max_file_bytes,
                "max_width": self.max_width, "max_height": self.max_height,
                "max_frames_per_video": self.max_frames_per_video if media_type == "video" else 0,
                "sampling": "open-even-close-dhash-v1" if media_type == "video" else "rgb-jpeg-resize-v1"}

    def _bind_identity(self, creative_id: str, ad_id: str, campaign_id: str, media_type: str,
                       asset_ref: str, visual: dict[str, Any], timestamps: list[str], cache_hit: bool) -> dict[str, Any]:
        limitations = list(visual["limitations"])
        if media_type == "video":
            limitations.extend([
                "Video observations use only the listed representative sampled frames; unsampled frames were not reviewed.",
                "Audio was not analyzed; no spoken-dialogue or music claims are made.",
            ])
        else:
            limitations.append("Visual inspection cannot guarantee text-reading accuracy; verify small or stylized text manually.")
        return {
            "creative_id": creative_id,
            "ad_id": ad_id,
            "campaign_id": campaign_id,
            "media_type": media_type,
            "asset_reference": asset_ref,
            "analysis_status": "analyzed",
            "observations": visual["observations"],
            "strengths": visual["strengths"],
            "weaknesses": visual["weaknesses"],
            "cta_analysis": visual["cta_analysis"],
            "audience_fit": visual["audience_fit"],
            "improvement_suggestions": visual["improvement_suggestions"],
            "sampled_timestamps": timestamps if media_type == "video" else [],
            "limitations": limitations,
            "model_name": str(getattr(self.provider, "model", "unknown")),
            "analysis_version": CREATIVE_ANALYSIS_VERSION,
            "cache_hit": cache_hit,
        }

    def _unavailable(self, creative_id: str, ad_id: str, campaign_id: str, media_type: str,
                     asset_ref: str, reason: str) -> dict[str, Any]:
        return {
            "creative_id": creative_id, "ad_id": ad_id, "campaign_id": campaign_id,
            "media_type": media_type, "asset_reference": asset_ref,
            "analysis_status": "unavailable", "observations": [], "strengths": [], "weaknesses": [],
            "cta_analysis": {"visibility": "unclear", "wording": None, "assessment": "No visual assessment was produced.",
                             "kind": "interpretation", "timestamps": []},
            "audience_fit": {"assessment": "not_assessed", "rationale": "No visual assessment was produced."},
            "improvement_suggestions": [], "sampled_timestamps": [],
            "limitations": [reason],
            "analysis_version": CREATIVE_ANALYSIS_VERSION, "cache_hit": False,
            "model_name": str(getattr(self.provider, "model", "unknown")),
        }


def _creative_schema_description() -> dict[str, Any]:
    return {
        "observations": [{"text": "string", "kind": "observable|interpretation", "timestamps": ["sampled timestamp"]}],
        "strengths": [{"text": "string", "kind": "observable|interpretation", "timestamps": ["sampled timestamp"]}],
        "weaknesses": [{"text": "string", "kind": "observable|interpretation", "timestamps": ["sampled timestamp"]}],
        "cta_analysis": {"visibility": "visible|not_visible|unclear|not_applicable", "wording": "string|null",
                         "assessment": "string", "kind": "observable|interpretation", "timestamps": ["sampled timestamp"]},
        "audience_fit": {"assessment": "plausible|mixed|unclear|not_assessed", "rationale": "string"},
        "improvement_suggestions": [{"suggestion": "string", "basis": "visual_observation|hypothesis", "timestamps": ["sampled timestamp"]}],
        "limitations": ["string"],
    }
