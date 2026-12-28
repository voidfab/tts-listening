"""Export an ordered list of takes as an FCPXML 1.11 NLE timeline.

Pure stdlib; zero audio or personal data in this module. The input is a takes JSON file: `[{"take_id", "path",
"duration_s", ...}]` or `{"takes": [...]}`. A listening page's `{"sittings": [...]}` call list is read too.
"""

from __future__ import annotations

import io
import json
import math
import wave
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import quote

try:
    from voicetune import _safe_io as _sio
except ModuleNotFoundError:
    import sys as _sio_sys
    from pathlib import Path as _SioPath

    for _sio_parent in _SioPath(__file__).resolve().parents:
        if (_sio_parent / "voicetune" / "_safe_io.py").is_file():
            if str(_sio_parent) not in _sio_sys.path:
                _sio_sys.path.insert(0, str(_sio_parent))
            break
    from voicetune import _safe_io as _sio

FCPXML_VERSION = "1.11"
MAX_TAKES_JSON_BYTES = 32 * 1024 * 1024


def _reject_nonfinite(tok: str) -> None:
    raise ValueError(f"non-finite JSON constant: {tok}")


def _check_xml_text(name: str, value: str, *, allow_empty: bool = True) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not allow_empty and not value.strip():
        raise ValueError(f"{name} must be non-empty")
    if any((ord(ch) < 0x20 and ch not in ("\t", "\n", "\r")) or ord(ch) in (0xFFFE, 0xFFFF) for ch in value):
        raise ValueError(f"{name} contains illegal XML control characters")
    return value


def _require_finite(name: str, value: Any, *, minimum: float | None = None, strict_min: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if minimum is not None:
        if strict_min and val <= minimum:
            raise ValueError(f"{name} must be > {minimum}, got {val}")
        if not strict_min and val < minimum:
            raise ValueError(f"{name} must be >= {minimum}, got {val}")
    return val


def _require_int(name: str, value: Any, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class TakeMarker:
    """Timeline marker relative to a bake take's start."""

    offset_s: float
    label: str
    note: str = ""
    kind: str = "standard"

    def __post_init__(self) -> None:
        off = _require_finite("offset_s", self.offset_s, minimum=0.0)
        _check_xml_text("marker label", self.label, allow_empty=False)
        _check_xml_text("marker note", self.note)
        _check_xml_text("marker kind", self.kind)
        object.__setattr__(self, "offset_s", off)
        object.__setattr__(self, "label", self.label.strip())


@dataclass(frozen=True)
class BakeTake:
    """Ordered TTS/voice bake take entry for NLE timeline export."""

    take_id: str
    path: str
    duration_s: float
    label: str = ""
    sample_rate_hz: int = 48000
    channels: int = 1
    pcm_format: str = "lpcm_f32"
    gap_after_s: float = 0.0
    markers: tuple[TakeMarker, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        _check_xml_text("take_id", self.take_id, allow_empty=False)
        _check_xml_text("path", self.path, allow_empty=False)
        _check_xml_text("label", self.label)
        _check_xml_text("pcm_format", self.pcm_format)
        dur = _require_finite("duration_s", self.duration_s, minimum=0.0, strict_min=True)
        sr = _require_int("sample_rate_hz", self.sample_rate_hz, minimum=1)
        ch = _require_int("channels", self.channels, minimum=1)
        gap = _require_finite("gap_after_s", self.gap_after_s, minimum=0.0)
        for marker in self.markers:
            if marker.offset_s > dur:
                raise ValueError(f"marker offset {marker.offset_s}s exceeds take duration {dur}s")
        object.__setattr__(self, "duration_s", dur)
        object.__setattr__(self, "sample_rate_hz", sr)
        object.__setattr__(self, "channels", ch)
        object.__setattr__(self, "gap_after_s", gap)


def _to_exact_fraction(seconds: float) -> Fraction:
    val = _require_finite("seconds", seconds, minimum=0.0)
    return Fraction(val).limit_denominator(1_000_000)


def quantize_to_frame(seconds: float, fps_frac: Fraction, *, allow_zero: bool = False) -> Fraction:
    val = _require_finite("seconds", seconds, minimum=0.0, strict_min=not allow_zero)
    if val == 0.0:
        return Fraction(0, 1)
    frames = int(round(val * float(fps_frac)))
    if not allow_zero:
        frames = max(1, frames)
    return Fraction(frames, 1) / fps_frac


def format_fcpxml_time(seconds: float | Fraction) -> str:
    frac = seconds if isinstance(seconds, Fraction) else _to_exact_fraction(seconds)
    if frac == 0:
        return "0s"
    if frac.denominator == 1:
        return f"{frac.numerator}s"
    return f"{frac.numerator}/{frac.denominator}s"


def format_smpte_timecode(seconds: float, *, fps: float = 24.0) -> str:
    val = _require_finite("seconds", seconds, minimum=0.0)
    rate = _require_finite("fps", fps, minimum=0.0, strict_min=True)
    fps_int = max(1, int(round(rate)))
    total_frames = int(round(val * rate))
    total_secs, frames = divmod(total_frames, fps_int)
    hours, rem = divmod(total_secs, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}:{frames:02d}"


def _path_to_file_uri(raw_path: str) -> str:
    if raw_path.startswith("file://"):
        return raw_path
    posix = Path(raw_path).as_posix()
    prefix = "file://" if posix.startswith("/") else "file:///"
    return prefix + quote(posix, safe="/:")


def _probe_wav(path: Path) -> tuple[float, int, int]:
    raw = _sio.read_bytes_safe(path, field="wav")
    with wave.open(io.BytesIO(raw), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        frames = w.getnframes()
    if sr <= 0 or ch <= 0 or frames <= 0:
        raise ValueError(f"wav file has no audio frames: {path}")
    return frames / sr, sr, ch


def _resolve_audio(rid: str, audio_dirs: Sequence[Path]) -> Path:
    if (
        not isinstance(rid, str)
        or not rid
        or rid in {".", ".."}
        or "/" in rid
        or "\\" in rid
        or ".." in rid
        or any(ord(ch) < 0x20 for ch in rid)
    ):
        raise ValueError(f"invalid render id: {rid!r}")
    for d in audio_dirs:
        cand = d / f"{rid}.wav"
        if cand.is_symlink():
            raise ValueError(f"refused symlink audio clip for render id {rid!r}")
        if cand.resolve().parent != d.resolve():
            raise ValueError(f"audio clip path escapes audio directory for render id {rid!r}")
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"audio clip not found for render id {rid!r}")


def _take_from_dict(raw: dict[str, Any], *, base_dir: Path) -> BakeTake:
    if not isinstance(raw, dict):
        raise ValueError("take entry must be a JSON object")
    take_id = str(raw.get("take_id") or raw.get("id") or "").strip()
    raw_path = str(raw.get("path") or "").strip()
    if not raw_path:
        raise ValueError(f"take {take_id!r} is missing 'path'")
    sr = raw.get("sample_rate_hz")
    ch = raw.get("channels")
    dur = raw.get("duration_s")
    resolved = Path(raw_path)
    if not resolved.is_absolute() and not raw_path.startswith("file://"):
        if "\x00" in raw_path or ".." in Path(raw_path).parts:
            raise ValueError(f"take {take_id!r} path escapes base directory: {raw_path!r}")
        candidate = base_dir / resolved
        if candidate.is_symlink():
            raise ValueError(f"refused symlink audio clip for take {take_id!r}")
        try:
            candidate.resolve().relative_to(base_dir.resolve())
        except ValueError as exc:
            raise ValueError(f"take {take_id!r} path escapes base directory: {raw_path!r}") from exc
        if candidate.is_file():
            resolved = candidate
    if dur is None:
        if resolved.is_symlink():
            raise ValueError(f"refused symlink audio clip for take {take_id!r}")
        if resolved.is_file() and resolved.suffix.lower() == ".wav":
            dur, probed_sr, probed_ch = _probe_wav(resolved)
            sr = probed_sr if sr is None else sr
            ch = probed_ch if ch is None else ch
        else:
            raise ValueError(f"take {take_id!r} needs 'duration_s' or an existing .wav at {raw_path!r}")
    markers = tuple(
        TakeMarker(
            offset_s=m["offset_s"],
            label=m["label"],
            note=str(m.get("note", "")),
            kind=str(m.get("kind", "standard")),
        )
        for m in raw.get("markers", ())
    )
    return BakeTake(
        take_id=take_id,
        path=raw_path,
        duration_s=dur,
        label=str(raw.get("label", "")),
        sample_rate_hz=48000 if sr is None else _require_int("sample_rate_hz", sr, minimum=1),
        channels=1 if ch is None else _require_int("channels", ch, minimum=1),
        pcm_format=str(raw.get("pcm_format", "lpcm_f32")),
        gap_after_s=_require_finite("gap_after_s", raw.get("gap_after_s", 0.0), minimum=0.0),
        markers=markers,
    )


def load_takes(path: Path, *, audio_dirs: Sequence[Path] = ()) -> list[BakeTake]:
    """Load ordered BakeTakes from a takes JSON file or a `sittings` call list."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"refused symlink takes file: {path.name}")
    if path.stat().st_size > MAX_TAKES_JSON_BYTES:
        raise ValueError(f"takes file exceeds size limit: {path.name}")
    try:
        data = json.loads(_sio.read_text_safe(path, encoding="utf-8"), parse_constant=_reject_nonfinite)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"invalid takes JSON in {path.name}: {exc}") from exc
    if isinstance(data, list):
        return [_take_from_dict(item, base_dir=path.parent) for item in data]
    if isinstance(data, dict) and isinstance(data.get("takes"), list):
        return [_take_from_dict(item, base_dir=path.parent) for item in data["takes"]]
    if isinstance(data, dict) and isinstance(data.get("sittings"), list):
        takes: list[BakeTake] = []
        search_dirs = list(audio_dirs)
        if not search_dirs:
            search_dirs = [path.parent.parent / "probe", path.parent.parent / "renders", path.parent]
        for s_idx, sitting in enumerate(data["sittings"], start=1):
            if not isinstance(sitting, list):
                raise ValueError(f"sitting #{s_idx} must be a list")
            for c_idx, call in enumerate(sitting, start=1):
                if not isinstance(call, dict):
                    raise ValueError(f"sitting #{s_idx} call #{c_idx} must be an object")
                voice = str(call.get("voice", "voice"))
                mood = str(call.get("mood", "mood"))
                line_no = call.get("line", c_idx)
                for side_key in ("left", "right"):
                    rid = call.get(side_key)
                    if not rid:
                        continue
                    wav_path = _resolve_audio(str(rid), search_dirs)
                    dur, sr, ch = _probe_wav(wav_path)
                    takes.append(
                        BakeTake(
                            take_id=str(rid),
                            path=str(wav_path),
                            duration_s=dur,
                            label=f"s{s_idx:02d} {voice}/{mood} l{line_no} ({side_key})",
                            sample_rate_hz=sr,
                            channels=ch,
                        )
                    )
        return takes
    raise ValueError(f"unsupported takes input shape in {path}")


def build_nle_timeline(
    takes: Sequence[BakeTake],
    *,
    project_name: str = "VoiceTune Listen Party",
    event_name: str = "Bake Takes",
    fps: float = 24.0,
    include_take_markers: bool = True,
    frame_align: bool = True,
) -> dict[str, Any]:
    """Assemble cumulative rational offsets, SMPTE timecodes, and markers for ordered bake takes."""
    if not takes:
        raise ValueError("takes must not be empty")
    _check_xml_text("project_name", project_name)
    _check_xml_text("event_name", event_name)
    rate = _require_finite("fps", fps, minimum=0.0, strict_min=True)
    fps_frac = _to_exact_fraction(rate)
    frame_dur = Fraction(1, 1) / fps_frac
    running_frac = Fraction(0, 1)
    clips: list[dict[str, Any]] = []
    all_markers: list[dict[str, Any]] = []

    def _to_rat(secs: float, *, allow_zero: bool) -> Fraction:
        if frame_align:
            return quantize_to_frame(secs, fps_frac, allow_zero=allow_zero)
        return _to_exact_fraction(secs)

    for idx, take in enumerate(takes):
        if not isinstance(take, BakeTake):
            raise TypeError("takes must contain BakeTake instances")
        dur_frac = _to_rat(take.duration_s, allow_zero=False)
        gap_frac = _to_rat(take.gap_after_s, allow_zero=True)
        offset_s = float(running_frac)
        end_frac = running_frac + dur_frac
        end_s = float(end_frac)
        clip_name = take.label or take.take_id

        clip_markers: list[dict[str, Any]] = []
        if include_take_markers:
            boundary = {
                "take_id": take.take_id,
                "offset_in_clip_s": 0.0,
                "offset_in_clip_fcpx": "0s",
                "timeline_offset_s": offset_s,
                "timeline_offset_fcpx": format_fcpxml_time(running_frac),
                "timecode_smpte": format_smpte_timecode(offset_s, fps=rate),
                "timecode_ms": int(round(offset_s * 1000.0)),
                "label": clip_name,
                "note": f"take:{take.take_id}",
                "kind": "take_start",
            }
            clip_markers.append(boundary)
            all_markers.append(boundary)

        for marker in take.markers:
            m_off_frac = _to_rat(marker.offset_s, allow_zero=True)
            m_tl_frac = running_frac + m_off_frac
            m_tl_s = float(m_tl_frac)
            entry = {
                "take_id": take.take_id,
                "offset_in_clip_s": float(m_off_frac),
                "offset_in_clip_fcpx": format_fcpxml_time(m_off_frac),
                "timeline_offset_s": m_tl_s,
                "timeline_offset_fcpx": format_fcpxml_time(m_tl_frac),
                "timecode_smpte": format_smpte_timecode(m_tl_s, fps=rate),
                "timecode_ms": int(round(m_tl_s * 1000.0)),
                "label": marker.label,
                "note": marker.note,
                "kind": marker.kind,
            }
            clip_markers.append(entry)
            all_markers.append(entry)

        clips.append(
            {
                "index": idx,
                "take_id": take.take_id,
                "label": clip_name,
                "path": take.path,
                "file_uri": _path_to_file_uri(take.path),
                "offset_s": offset_s,
                "duration_s": float(dur_frac),
                "end_s": end_s,
                "gap_after_s": float(gap_frac),
                "offset_fcpx": format_fcpxml_time(running_frac),
                "duration_fcpx": format_fcpxml_time(dur_frac),
                "offset_smpte": format_smpte_timecode(offset_s, fps=rate),
                "end_smpte": format_smpte_timecode(end_s, fps=rate),
                "sample_rate_hz": take.sample_rate_hz,
                "channels": take.channels,
                "pcm_format": take.pcm_format,
                "markers": clip_markers,
            }
        )
        running_frac = end_frac + gap_frac

    total_s = float(running_frac)
    seq_rate = takes[0].sample_rate_hz
    seq_channels = max(t.channels for t in takes)
    return {
        "schema": "voicetune.listen_export.timeline/1",
        "fcpxml_version": FCPXML_VERSION,
        "project_name": project_name,
        "event_name": event_name,
        "fps": rate,
        "frame_duration_fcpx": format_fcpxml_time(frame_dur),
        "sample_rate_hz": seq_rate,
        "audio_layout": "stereo" if seq_channels >= 2 else "mono",
        "clip_count": len(clips),
        "total_duration_s": total_s,
        "total_duration_fcpx": format_fcpxml_time(running_frac),
        "total_timecode": format_smpte_timecode(total_s, fps=rate),
        "clips": clips,
        "markers": all_markers,
    }


def export_fcpxml(
    takes: Sequence[BakeTake],
    *,
    project_name: str = "VoiceTune Listen Party",
    event_name: str = "Bake Takes",
    fps: float = 24.0,
    include_take_markers: bool = True,
    frame_align: bool = True,
) -> str:
    """Export ordered bake takes as valid FCPXML 1.11 with cumulative frame-aligned clip offsets."""
    timeline = build_nle_timeline(
        takes,
        project_name=project_name,
        event_name=event_name,
        fps=fps,
        include_take_markers=include_take_markers,
        frame_align=frame_align,
    )
    frame_dur = str(timeline["frame_duration_fcpx"])

    root = ET.Element("fcpxml", {"version": FCPXML_VERSION})
    resources = ET.SubElement(root, "resources")
    ET.SubElement(
        resources,
        "format",
        {
            "id": "r1",
            "name": f"FFVideoFormat1080p{int(round(timeline['fps']))}",
            "frameDuration": frame_dur,
            "width": "1920",
            "height": "1080",
        },
    )

    asset_ids: list[str] = []
    for idx, clip in enumerate(timeline["clips"]):
        asset_id = f"r{idx + 2}"
        asset_ids.append(asset_id)
        ET.SubElement(
            resources,
            "asset",
            {
                "id": asset_id,
                "name": str(clip["label"]),
                "src": str(clip["file_uri"]),
                "start": "0s",
                "duration": str(clip["duration_fcpx"]),
                "hasAudio": "1",
                "audioSources": "1",
                "audioChannels": str(clip["channels"]),
                "audioRate": str(clip["sample_rate_hz"]),
            },
        )

    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", {"name": str(timeline["event_name"])})
    project = ET.SubElement(event, "project", {"name": str(timeline["project_name"])})
    seq_rate_hz = int(timeline["sample_rate_hz"])
    audio_rate_label = "48k" if seq_rate_hz == 48000 else ("44.1k" if seq_rate_hz == 44100 else str(seq_rate_hz))
    sequence = ET.SubElement(
        project,
        "sequence",
        {
            "format": "r1",
            "duration": str(timeline["total_duration_fcpx"]),
            "tcStart": "0s",
            "tcFormat": "NDF",
            "audioLayout": str(timeline["audio_layout"]),
            "audioRate": audio_rate_label,
        },
    )
    spine = ET.SubElement(sequence, "spine")

    for asset_id, clip in zip(asset_ids, timeline["clips"]):
        clip_el = ET.SubElement(
            spine,
            "asset-clip",
            {
                "ref": asset_id,
                "offset": str(clip["offset_fcpx"]),
                "name": str(clip["label"]),
                "start": "0s",
                "duration": str(clip["duration_fcpx"]),
                "audioRole": "dialogue",
            },
        )
        for marker in clip["markers"]:
            attrs = {
                "start": str(marker["offset_in_clip_fcpx"]),
                "duration": frame_dur,
                "value": str(marker["label"]),
            }
            if marker["note"]:
                attrs["note"] = str(marker["note"])
            tag = "chapter-marker" if marker["kind"] == "chapter" else "marker"
            ET.SubElement(clip_el, tag, attrs)

    ET.indent(root, space="  ")
    xml_body = ET.tostring(root, encoding="unicode")
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n{xml_body}\n'
