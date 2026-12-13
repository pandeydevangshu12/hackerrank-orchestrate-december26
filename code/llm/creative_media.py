from __future__ import annotations

import hashlib
import json
import math
import shutil
import sqlite3
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class CreativeAssetError(RuntimeError):
    pass


class MediaDependencyError(CreativeAssetError):
    pass


@dataclass(frozen=True)
class VideoFrame:
    timestamp_seconds: float
    timestamp: str
    jpeg_bytes: bytes


def asset_paths(media_path: str | None) -> list[str]:
    """Return only explicitly listed source paths; do not infer asset names."""
    if not media_path:
        return []
    return [line.strip().replace("\\", "/") for line in media_path.splitlines() if line.strip()]


def resolve_asset(dataset_root: str | Path, media_path: str) -> Path:
    root = Path(dataset_root).resolve()
    path = (root / media_path).resolve()
    if path != root and root not in path.parents:
        raise CreativeAssetError("media_path escapes the dataset directory")
    return path


def sha256_file(path: str | Path, max_bytes: int) -> str:
    path = Path(path)
    if not path.is_file():
        raise CreativeAssetError("asset file is missing")
    size = path.stat().st_size
    if size <= 0:
        raise CreativeAssetError("asset file is empty")
    if size > max_bytes:
        raise CreativeAssetError(f"asset size {size} exceeds the configured {max_bytes}-byte limit")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_jpeg(path: str | Path, *, max_bytes: int, max_width: int, max_height: int) -> tuple[str, bytes]:
    path = Path(path)
    digest = sha256_file(path, max_bytes)
    if path.suffix.casefold() not in {".jpg", ".jpeg"}:
        raise CreativeAssetError("image path is not a supported JPG/JPEG asset")
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise MediaDependencyError("Pillow is required for JPG analysis; install Pillow to enable it.") from exc
    try:
        with Image.open(path) as source:
            if source.format != "JPEG":
                raise CreativeAssetError("file contents are not JPEG despite the source media_path")
            source.load()
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
            from io import BytesIO
            output = BytesIO()
            image.save(output, format="JPEG", quality=85, optimize=True)
            return digest, output.getvalue()
    except CreativeAssetError:
        raise
    except Exception as exc:
        raise CreativeAssetError(f"JPG is corrupt or unreadable: {type(exc).__name__}: {exc}") from exc


class CreativeAnalysisCache:
    """Small SQLite cache keyed by source bytes, model, schema, prompt and config."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS creative_analysis_cache (cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL)")

    @staticmethod
    def key(*, asset_sha256: str, model: str, analysis_version: str,
            schema_version: str, config: dict[str, Any], prompt_version: str,
            ad_context: dict[str, Any]) -> str:
        normalized = json.dumps({
            "asset_sha256": asset_sha256,
            "model": model,
            "analysis_version": analysis_version,
            "schema_version": schema_version,
            "config": config,
            "prompt_version": prompt_version,
            "ad_context": ad_context,
        }, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        with sqlite3.connect(self.path) as connection:
            row = connection.execute("SELECT payload FROM creative_analysis_cache WHERE cache_key=?", (key,)).fetchone()
        if row is None:
            return None
        try:
            payload = json.loads(row[0])
            return payload if isinstance(payload, dict) else None
        except json.JSONDecodeError:
            self.delete(key)
            return None

    def put(self, key: str, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
        with sqlite3.connect(self.path) as connection:
            connection.execute("INSERT OR REPLACE INTO creative_analysis_cache(cache_key,payload) VALUES (?,?)", (key, encoded))

    def delete(self, key: str) -> None:
        with sqlite3.connect(self.path) as connection:
            connection.execute("DELETE FROM creative_analysis_cache WHERE cache_key=?", (key,))


class FFmpegFrameExtractor:
    def __init__(self, *, ffmpeg: str | None = None, ffprobe: str | None = None,
                 max_frames: int = 4, max_file_bytes: int = 100_000_000,
                 max_width: int = 1280, max_height: int = 720, timeout_seconds: int = 30):
        self.ffmpeg = ffmpeg or shutil.which("ffmpeg")
        self.ffprobe = ffprobe or shutil.which("ffprobe")
        self.max_frames = max(1, int(max_frames))
        self.max_file_bytes = max_file_bytes
        self.max_width = max_width
        self.max_height = max_height
        self.timeout_seconds = timeout_seconds

    def probe(self, path: str | Path) -> dict[str, Any]:
        if not self.ffmpeg or not self.ffprobe:
            raise MediaDependencyError("FFmpeg and ffprobe are required for MP4 analysis.")
        sha256_file(path, self.max_file_bytes)
        try:
            result = subprocess.run(
                [self.ffprobe, "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height",
                 "-of", "json", str(path)], check=True, capture_output=True, text=True,
                timeout=self.timeout_seconds,
            )
            metadata = json.loads(result.stdout)
            duration = float(metadata.get("format", {}).get("duration", 0))
            streams = [stream for stream in metadata.get("streams", []) if stream.get("codec_type") == "video"]
            if not math.isfinite(duration) or duration <= 0 or not streams:
                raise CreativeAssetError("video is empty or has no usable video stream")
            return {"duration": duration, "width": int(streams[0].get("width") or 0),
                    "height": int(streams[0].get("height") or 0)}
        except CreativeAssetError:
            raise
        except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            raise CreativeAssetError(f"MP4 probe failed: {type(exc).__name__}: {exc}") from exc

    def planned_timestamps(self, duration: float) -> list[float]:
        count = min(self.max_frames, max(1, int(self.max_frames)))
        if count == 1:
            return [max(0.0, duration / 2)]
        end = max(0.0, duration - min(0.05, duration / 1000))
        if count == 2:
            raw = [0.0, end]
        else:
            raw = [0.0] + [duration * i / (count - 1) for i in range(1, count - 1)] + [end]
        unique: list[float] = []
        for timestamp in raw:
            timestamp = min(max(timestamp, 0.0), end)
            if not unique or timestamp - unique[-1] >= 0.01:
                unique.append(timestamp)
        return unique[:count]

    def extract(self, path: str | Path) -> tuple[dict[str, Any], list[VideoFrame]]:
        path = Path(path)
        if path.suffix.casefold() != ".mp4":
            raise CreativeAssetError("video asset is not an MP4 file")
        metadata = self.probe(path)
        timestamps = self.planned_timestamps(metadata["duration"])
        frames: list[VideoFrame] = []
        hashes: list[int] = []
        with tempfile.TemporaryDirectory(prefix="phase5b-frames-") as temp_dir:
            for index, timestamp in enumerate(timestamps):
                output_path = Path(temp_dir) / f"frame-{index:02d}.jpg"
                vf = f"scale='min({self.max_width},iw)':'min({self.max_height},ih)':force_original_aspect_ratio=decrease"
                try:
                    subprocess.run(
                        [self.ffmpeg, "-nostdin", "-v", "error", "-ss", f"{timestamp:.3f}", "-i", str(path),
                         "-frames:v", "1", "-vf", vf, "-q:v", "3", "-y", str(output_path)],
                        check=True, capture_output=True, timeout=self.timeout_seconds,
                    )
                except (OSError, subprocess.SubprocessError) as exc:
                    raise CreativeAssetError(f"FFmpeg frame extraction failed: {type(exc).__name__}: {exc}") from exc
                if not output_path.is_file() or output_path.stat().st_size == 0:
                    continue
                image_bytes = output_path.read_bytes()
                frame_hash = _difference_hash(image_bytes)
                if frame_hash is not None and any((frame_hash ^ old).bit_count() <= 4 for old in hashes):
                    continue
                if frame_hash is not None:
                    hashes.append(frame_hash)
                frames.append(VideoFrame(timestamp, format_timestamp(timestamp), image_bytes))
        if not frames:
            raise CreativeAssetError("video yielded no distinct representative frames")
        return metadata, frames


def format_timestamp(seconds: float) -> str:
    total_ms = max(0, round(seconds * 1000))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{millis:03d}"


def _difference_hash(image_bytes: bytes) -> int | None:
    try:
        from io import BytesIO
        from PIL import Image
        with Image.open(BytesIO(image_bytes)) as image:
            gray = image.convert("L").resize((9, 8))
            pixels = list(gray.tobytes())
        bits = 0
        for y in range(8):
            for x in range(8):
                bits = (bits << 1) | int(pixels[y * 9 + x] > pixels[y * 9 + x + 1])
        return bits
    except Exception:
        return None
