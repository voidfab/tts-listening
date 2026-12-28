"""Head-contamination gate: detect sound before the first word in TTS renders.

Pure Python standard library (zero external dependencies). Supports aligned mode
(given ``first_word_onset_s`` from forced alignment or STT timestamps) and an
aligner-free two-stage energy envelope fallback that locates sustained primary
speech onset (``>= 60 ms``) and flags detached pre-word clicks, bursts, or
elevated breath/noise floors.
"""

from __future__ import annotations

import argparse
import array
import io
import json
import math
import sys
import wave
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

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

FRAME_MS = 10.0
GUARD_MS = 30.0
MIN_SPEECH_MS = 60.0
ONSET_REL_DB = 14.0
VAD_REL_DB = 25.0
VAD_FLOOR_DBFS = -55.0
MIN_SPEECH_DBFS = -60.0
FLOOR_DBFS = -120.0

MAX_HEAD_TO_SPEECH_DB = -35.0
HEAD_RMS_FLOOR_DBFS = -52.0
CLICK_PEAK_DBFS = -24.0
CLICK_CREST_DB = 11.0
CLICK_MAX_BURST_MS = 30.0
BURST_REL_SPEECH_DB = -22.0
NOISE_COVERAGE_RATIO = 0.70
NOISE_ZCR_THRESHOLD = 0.22

DETACHED_BURST_MAX_MS = 160.0
DETACHED_GAP_MIN_MS = 100.0
DETACHED_GAP_MAX_START_MS = 700.0

PCM16_FULL_SCALE = 32768.0
DEFAULT_TOP_K = 10
DEFAULT_MIN_PASS_RATE = 1.0


def _finite(value: object, name: str, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: expected finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name}: expected finite number, got {value!r}")
    if lo is not None and out < lo:
        raise ValueError(f"{name}: expected >= {lo}, got {out}")
    if hi is not None and out > hi:
        raise ValueError(f"{name}: expected <= {hi}, got {out}")
    return out


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name}: expected positive int, got {value!r}")
    return value


def _amp_to_dbfs(amp: float) -> float:
    if amp <= 1e-6:
        return FLOOR_DBFS
    return max(FLOOR_DBFS, 20.0 * math.log10(amp))


def _percentile(values: Sequence[float], quantile: float) -> float:
    if isinstance(quantile, bool) or not isinstance(quantile, (int, float)) or not math.isfinite(float(quantile)):
        raise ValueError(f"quantile must be finite, got {quantile!r}")
    if not values:
        raise ValueError("percentile requires at least one value")
    clean: list[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"non-finite value in percentile input: {v!r}")
        clean.append(float(v))
    ordered = sorted(clean)
    pos = max(0.0, min(1.0, float(quantile))) * (len(ordered) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _median(values: Sequence[float]) -> float:
    return _percentile(values, 0.5)


def _normalize_samples(samples: Sequence[float | int], full_scale: float | None = None) -> list[float]:
    ndim = getattr(samples, "ndim", None)
    if ndim is not None and ndim != 1:
        raise ValueError(f"samples must be 1-D, got {ndim}-D")
    raw = samples.tolist() if hasattr(samples, "tolist") else list(samples)
    if not raw:
        raise ValueError("samples must not be empty")
    vals: list[float] = []
    peak_raw = 0.0
    for idx, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"samples[{idx}]: expected finite number, got {item!r}")
        fv = float(item)
        if not math.isfinite(fv):
            raise ValueError(f"samples[{idx}]: expected finite number, got {item!r}")
        vals.append(fv)
        av = abs(fv)
        if av > peak_raw:
            peak_raw = av
    if full_scale is not None:
        scale = _finite(full_scale, "full_scale")
        if scale <= 0.0:
            raise ValueError(f"full_scale must be > 0, got {full_scale}")
    elif peak_raw > 2.0:
        scale = PCM16_FULL_SCALE
    else:
        scale = 1.0
    if scale == 1.0:
        return vals
    inv = 1.0 / scale
    return [v * inv for v in vals]


def read_wav_mono(path: Path | str) -> tuple[list[float], int]:
    """Read an uncompressed PCM WAV file into mono float samples in [-1, 1]."""
    p = Path(path)
    try:
        raw_file = _sio.read_bytes_safe(p, field="wav", max_bytes=64 * 1024 * 1024)
        with wave.open(io.BytesIO(raw_file), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sample_rate = wf.getframerate()
            nframes = wf.getnframes()
            comptype = wf.getcomptype()
            raw = wf.readframes(nframes)
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError(f"{p.name}: malformed WAV ({exc})") from exc

    if comptype != "NONE":
        raise ValueError(f"{p.name}: unsupported WAV compression {comptype!r}")
    if channels <= 0 or sample_rate <= 0:
        raise ValueError(f"{p.name}: invalid WAV geometry (channels={channels}, sample_rate={sample_rate})")
    if nframes <= 0 or not raw:
        raise ValueError(f"{p.name}: WAV contains zero audio frames")
    expected_bytes = nframes * channels * sampwidth
    if len(raw) != expected_bytes:
        raise ValueError(f"{p.name}: truncated WAV data ({len(raw)} of {expected_bytes} bytes)")

    interleaved: list[float]
    if sampwidth == 1:
        buf_u8 = array.array("B")
        buf_u8.frombytes(raw)
        interleaved = [(s - 128.0) / 128.0 for s in buf_u8]
    elif sampwidth == 2:
        buf_i16 = array.array("h")
        buf_i16.frombytes(raw)
        if sys.byteorder == "big":
            buf_i16.byteswap()
        interleaved = [s / PCM16_FULL_SCALE for s in buf_i16]
    elif sampwidth == 3:
        scale_24 = float(1 << 23)
        interleaved = [
            int.from_bytes(raw[i : i + 3], byteorder="little", signed=True) / scale_24 for i in range(0, len(raw), 3)
        ]
    elif sampwidth == 4:
        buf_i32 = array.array("i")
        buf_i32.frombytes(raw)
        if sys.byteorder == "big":
            buf_i32.byteswap()
        scale_32 = float(1 << 31)
        interleaved = [s / scale_32 for s in buf_i32]
    else:
        raise ValueError(f"{p.name}: unsupported PCM sample width {sampwidth} bytes")

    if channels == 1:
        return interleaved, sample_rate
    inv_ch = 1.0 / channels
    mono = [sum(interleaved[i : i + channels]) * inv_ch for i in range(0, len(interleaved), channels)]
    return mono, sample_rate


def _frame_metrics(samples: Sequence[float], sample_rate: int, frame_ms: float) -> list[dict[str, float]]:
    win = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    n = len(samples)
    frames: list[dict[str, float]] = []
    for start in range(0, n, win):
        end = start + win
        if end > n:
            break
        seg = samples[start:end]
        sq_sum = 0.0
        peak = 0.0
        zcr_hits = 0
        prev = seg[0]
        for s in seg:
            sq_sum += s * s
            av = abs(s)
            if av > peak:
                peak = av
            if (prev < 0.0 <= s) or (prev >= 0.0 > s):
                zcr_hits += 1
            prev = s
        rms = math.sqrt(sq_sum / len(seg))
        rms_db = _amp_to_dbfs(rms)
        peak_db = _amp_to_dbfs(peak)
        frames.append(
            {
                "start_s": start / sample_rate,
                "end_s": end / sample_rate,
                "rms_db": rms_db,
                "peak_db": peak_db,
                "crest_db": peak_db - rms_db if rms > 1e-6 else 0.0,
                "zcr": zcr_hits / max(len(seg) - 1, 1),
            }
        )
    return frames


def _speech_rms_from_frames(frames: Sequence[Mapping[str, float]], start_idx: int = 0) -> float:
    region = frames[start_idx:] if start_idx < len(frames) else frames
    if not region:
        return FLOOR_DBFS
    rms_vals = [f["rms_db"] for f in region]
    p95 = _percentile(rms_vals, 0.95)
    vad_thresh = max(p95 - VAD_REL_DB, VAD_FLOOR_DBFS)
    voiced = [v for v in rms_vals if v > vad_thresh]
    if voiced:
        return _median(voiced)
    return _median(rms_vals)


def _contiguous_runs(flags: Sequence[bool]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    idx = 0
    total = len(flags)
    while idx < total:
        if not flags[idx]:
            idx += 1
            continue
        start = idx
        while idx < total and flags[idx]:
            idx += 1
        runs.append((start, idx))
    return runs


def _detect_primary_onset_s(
    frames: Sequence[Mapping[str, float]],
    frame_ms: float,
    min_speech_ms: float,
) -> tuple[float | None, float]:
    """Two-stage envelope detector locating sustained primary speech onset (>= min_speech_ms)."""
    if not frames:
        return None, FLOOR_DBFS
    clip_speech_db = _speech_rms_from_frames(frames, 0)
    if clip_speech_db <= MIN_SPEECH_DBFS:
        return None, clip_speech_db

    # Stage 1: coarse activity mask at speech-relative onset bar (excludes quiet noise floors).
    onset_thresh = max(clip_speech_db - ONSET_REL_DB, VAD_FLOOR_DBFS + 5.0)
    active = [f["rms_db"] >= onset_thresh for f in frames]
    runs = _contiguous_runs(active)

    # Stage 2: locate first sustained primary word run (>= min_speech_ms), skipping detached early bursts.
    min_frames = max(1, int(math.ceil(min_speech_ms / frame_ms)))
    sustained = [(a, b) for (a, b) in runs if (b - a) >= min_frames]
    if not sustained:
        return None, clip_speech_db

    onset_idx = sustained[0][0]
    if len(sustained) >= 2:
        a0, b0 = sustained[0]
        a1, b1 = sustained[1]
        dur0_ms = (b0 - a0) * frame_ms
        gap_ms = (a1 - b0) * frame_ms
        gap_start_ms = b0 * frame_ms
        if (
            dur0_ms < DETACHED_BURST_MAX_MS
            and gap_ms >= DETACHED_GAP_MIN_MS
            and gap_start_ms <= DETACHED_GAP_MAX_START_MS
            and (b1 - a1) > (b0 - a0)
        ):
            onset_idx = a1

    speech_db = _speech_rms_from_frames(frames, onset_idx)
    return frames[onset_idx]["start_s"], speech_db


def detect_head_contamination(
    samples: Sequence[float | int],
    sample_rate: int,
    first_word_onset_s: float | None = None,
    *,
    full_scale: float | None = None,
    frame_ms: float = FRAME_MS,
    guard_ms: float = GUARD_MS,
    min_speech_ms: float = MIN_SPEECH_MS,
    max_head_to_speech_db: float = MAX_HEAD_TO_SPEECH_DB,
    head_rms_floor_dbfs: float = HEAD_RMS_FLOOR_DBFS,
    click_peak_dbfs: float = CLICK_PEAK_DBFS,
    click_crest_db: float = CLICK_CREST_DB,
    click_max_burst_ms: float = CLICK_MAX_BURST_MS,
) -> dict[str, Any]:
    """Inspect the pre-word head region and return fail-closed contamination metrics and verdict."""
    sr = _positive_int(sample_rate, "sample_rate")
    frame_ms_f = _finite(frame_ms, "frame_ms", lo=1.0, hi=100.0)
    guard_ms_f = _finite(guard_ms, "guard_ms", lo=0.0, hi=500.0)
    min_speech_ms_f = _finite(min_speech_ms, "min_speech_ms", lo=10.0, hi=2000.0)
    head_rel_limit = _finite(max_head_to_speech_db, "max_head_to_speech_db", lo=-100.0, hi=0.0)
    head_floor_db = _finite(head_rms_floor_dbfs, "head_rms_floor_dbfs", lo=-120.0, hi=0.0)
    click_peak_limit = _finite(click_peak_dbfs, "click_peak_dbfs", lo=-100.0, hi=0.0)
    click_crest_limit = _finite(click_crest_db, "click_crest_db", lo=0.0, hi=60.0)
    click_max_ms = _finite(click_max_burst_ms, "click_max_burst_ms", lo=1.0, hi=200.0)
    if first_word_onset_s is not None:
        onset_arg: float | None = _finite(first_word_onset_s, "first_word_onset_s", lo=0.0)
    else:
        onset_arg = None

    xs = _normalize_samples(samples, full_scale)
    duration_s = len(xs) / sr
    frames = _frame_metrics(xs, sr, frame_ms_f)

    if onset_arg is not None:
        onset_source = "aligned"
        onset_s: float | None = onset_arg
        onset_idx = min(len(frames), int(round((onset_arg * 1000.0) / frame_ms_f)))
        speech_db = _speech_rms_from_frames(frames, onset_idx if onset_idx < len(frames) else 0)
    else:
        onset_source = "envelope"
        onset_s, speech_db = _detect_primary_onset_s(frames, frame_ms_f, min_speech_ms_f)

    if onset_s is None or speech_db <= MIN_SPEECH_DBFS:
        return {
            "gate": "head_contamination",
            "passed": False,
            "pass": False,
            "reason": "no_speech",
            "onset_source": onset_source,
            "first_word_onset_s": None if onset_s is None else round(onset_s, 4),
            "head_window_s": 0.0,
            "duration_s": round(duration_s, 4),
            "sample_rate": sr,
            "pre_word_peak_dbfs": FLOOR_DBFS,
            "pre_word_rms_dbfs": FLOOR_DBFS,
            "speech_rms_dbfs": round(speech_db, 3),
            "head_to_speech_db": round(FLOOR_DBFS - speech_db, 3),
            "contaminated_ms": 0.0,
            "burst_count": 0,
            "first_burst_s": None,
        }

    head_end_s = max(0.0, min(duration_s, onset_s - guard_ms_f / 1000.0))
    head_end_sample = int(round(head_end_s * sr))
    head_frames = [f for f in frames if f["end_s"] <= head_end_s + 1e-9]

    if head_end_sample <= 0 or not head_frames:
        return {
            "gate": "head_contamination",
            "passed": True,
            "pass": True,
            "reason": "clean",
            "onset_source": onset_source,
            "first_word_onset_s": round(onset_s, 4),
            "head_window_s": round(head_end_s, 4),
            "duration_s": round(duration_s, 4),
            "sample_rate": sr,
            "pre_word_peak_dbfs": FLOOR_DBFS,
            "pre_word_rms_dbfs": FLOOR_DBFS,
            "speech_rms_dbfs": round(speech_db, 3),
            "head_to_speech_db": round(FLOOR_DBFS - speech_db, 3),
            "contaminated_ms": 0.0,
            "burst_count": 0,
            "first_burst_s": None,
        }

    head_slice = xs[:head_end_sample]
    pre_peak = max(abs(v) for v in head_slice)
    pre_rms = math.sqrt(sum(v * v for v in head_slice) / len(head_slice))
    pre_peak_dbfs = _amp_to_dbfs(pre_peak)
    pre_rms_dbfs = _amp_to_dbfs(pre_rms)
    max_head_frame_rms_db = max(f["rms_db"] for f in head_frames)
    head_to_speech_db = max_head_frame_rms_db - speech_db

    rms_bar = max(speech_db + head_rel_limit, head_floor_db)
    flags: list[bool] = []
    for f in head_frames:
        rms_hit = f["rms_db"] > rms_bar
        click_hit = f["peak_db"] >= click_peak_limit and f["crest_db"] >= click_crest_limit
        flags.append(rms_hit or click_hit)

    runs = _contiguous_runs(flags)
    contaminated_frames = [f for f, flag in zip(head_frames, flags, strict=True) if flag]
    contaminated_ms = len(contaminated_frames) * frame_ms_f
    burst_count = len(runs)
    first_burst_s = round(head_frames[runs[0][0]]["start_s"], 4) if runs else None

    if not runs:
        passed = True
        reason = "clean"
    else:
        passed = False
        coverage = len(contaminated_frames) / len(head_frames)
        max_burst_ms = max((b - a) * frame_ms_f for a, b in runs)
        max_crest = max(f["crest_db"] for f in contaminated_frames)
        mean_zcr = sum(f["zcr"] for f in contaminated_frames) / len(contaminated_frames)

        if max_burst_ms <= click_max_ms and (pre_peak_dbfs >= click_peak_limit or max_crest >= click_crest_limit):
            reason = "head_click"
        elif (
            coverage >= NOISE_COVERAGE_RATIO
            or mean_zcr >= NOISE_ZCR_THRESHOLD
            or head_to_speech_db < BURST_REL_SPEECH_DB
        ):
            reason = "elevated_head_noise"
        else:
            reason = "pre_word_speech_burst"

    return {
        "gate": "head_contamination",
        "passed": passed,
        "pass": passed,
        "reason": reason,
        "onset_source": onset_source,
        "first_word_onset_s": round(onset_s, 4),
        "head_window_s": round(head_end_s, 4),
        "duration_s": round(duration_s, 4),
        "sample_rate": sr,
        "pre_word_peak_dbfs": round(pre_peak_dbfs, 3),
        "pre_word_rms_dbfs": round(pre_rms_dbfs, 3),
        "speech_rms_dbfs": round(speech_db, 3),
        "head_to_speech_db": round(head_to_speech_db, 3),
        "contaminated_ms": round(contaminated_ms, 2),
        "burst_count": burst_count,
        "first_burst_s": first_burst_s,
    }


def _load_manifest_entries(
    render_manifest: Path | str | Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], Path | None]:
    if not isinstance(render_manifest, (str, Path)):
        entries = [dict(row) for row in render_manifest]
        return entries, None

    p = Path(render_manifest)
    if p.is_symlink():
        raise ValueError(f"{p.name}: symlinks are not allowed")
    if p.is_dir():
        manifest_jsonl = p / "manifest.jsonl"
        if manifest_jsonl.is_file() and not manifest_jsonl.is_symlink():
            return _load_manifest_entries(manifest_jsonl)
        wavs = sorted(w for w in p.glob("*.wav") if not w.is_symlink())
        return [{"id": w.stem, "path": str(w.absolute())} for w in wavs], p  # absolute: no base folder is joined again
    if not p.is_file():
        raise ValueError(f"{p}: render manifest does not exist")

    text = _sio.read_text_safe(p, encoding="utf-8")
    if p.suffix.lower() == ".jsonl":
        rows = [json.loads(line, parse_constant=_sio.reject_nonfinite) for line in text.splitlines() if line.strip()]
        if not all(isinstance(r, Mapping) for r in rows):
            raise ValueError(f"{p.name}: each JSONL line must be a JSON object")
        return [dict(r) for r in rows], p.parent

    parsed = json.loads(text, parse_constant=_sio.reject_nonfinite)
    if isinstance(parsed, list):
        if not all(isinstance(r, Mapping) for r in parsed):
            raise ValueError(f"{p.name}: manifest list must contain JSON objects")
        return [dict(r) for r in parsed], p.parent
    if isinstance(parsed, Mapping):
        for key in ("clips", "renders", "items", "entries"):
            val = parsed.get(key)
            if isinstance(val, list):
                if not all(isinstance(r, Mapping) for r in val):
                    raise ValueError(f"{p.name}: {key!r} must contain JSON objects")
                return [dict(r) for r in val], p.parent
    raise ValueError(f"{p.name}: unsupported render manifest JSON structure")


def _extract_entry_path(entry: Mapping[str, Any], base_dir: Path | None) -> Path:
    raw = entry.get("path") or entry.get("wav") or entry.get("wav_path") or entry.get("audio_path")
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("manifest entry missing audio path")
    p = Path(raw)
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    return p


def _extract_onset_s(entry: Mapping[str, Any]) -> float | None:
    if entry.get("first_word_onset_s") is not None:
        return _finite(entry["first_word_onset_s"], "first_word_onset_s", lo=0.0)
    if entry.get("t_w1") is not None:
        return _finite(entry["t_w1"], "t_w1", lo=0.0)
    if entry.get("first_word_ms") is not None:
        return _finite(entry["first_word_ms"], "first_word_ms", lo=0.0) / 1000.0
    return None


def _offender_sort_key(row: Mapping[str, Any]) -> tuple[int, float, float, float, str]:
    invalid_rank = 1 if row.get("reason") == "invalid_audio" else 0
    return (
        invalid_rank,
        float(row.get("head_to_speech_db", FLOOR_DBFS)),
        float(row.get("pre_word_peak_dbfs", FLOOR_DBFS)),
        float(row.get("contaminated_ms", 0.0)),
        str(row.get("id", "")),
    )


def audit_render_dir_heads(
    render_manifest: Path | str | Sequence[Mapping[str, Any]],
    *,
    base_dir: Path | str | None = None,
    min_pass_rate: float = DEFAULT_MIN_PASS_RATE,
    top_k: int = DEFAULT_TOP_K,
    guard_ms: float = GUARD_MS,
    max_head_to_speech_db: float = MAX_HEAD_TO_SPEECH_DB,
) -> dict[str, Any]:
    """Batch-audit rendered WAVs from a manifest or directory and summarize offenders."""
    min_rate = _finite(min_pass_rate, "min_pass_rate", lo=0.0, hi=1.0)
    top_k_i = _positive_int(top_k, "top_k")
    entries, inferred_base = _load_manifest_entries(render_manifest)
    resolved_base = Path(base_dir) if base_dir is not None else inferred_base

    results: list[dict[str, Any]] = []
    reason_counts: dict[str, int] = {}
    passed_count = 0

    for idx, entry in enumerate(entries):
        clip_id = str(entry.get("id") or f"clip_{idx:04d}")
        wav_path: Path | None = None
        try:
            wav_path = _extract_entry_path(entry, resolved_base)
            if "id" not in entry:
                clip_id = wav_path.stem
            onset_s = _extract_onset_s(entry)
            samples, sr = read_wav_mono(wav_path)
            verdict = detect_head_contamination(
                samples,
                sr,
                first_word_onset_s=onset_s,
                guard_ms=guard_ms,
                max_head_to_speech_db=max_head_to_speech_db,
            )
            row: dict[str, Any] = {"id": clip_id, "path": str(wav_path), **verdict}
        except (ValueError, OSError) as exc:
            row = {
                "id": clip_id,
                "path": "" if wav_path is None else str(wav_path),
                "gate": "head_contamination",
                "passed": False,
                "pass": False,
                "reason": "invalid_audio",
                "error": str(exc),
                "pre_word_peak_dbfs": FLOOR_DBFS,
                "pre_word_rms_dbfs": FLOOR_DBFS,
                "speech_rms_dbfs": FLOOR_DBFS,
                "head_to_speech_db": 0.0,
                "contaminated_ms": 0.0,
                "burst_count": 0,
                "first_burst_s": None,
            }
        results.append(row)
        reason = str(row["reason"])
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
        if row["passed"]:
            passed_count += 1

    total = len(results)
    failed_count = total - passed_count
    pass_rate = (passed_count / total) if total > 0 else 0.0
    overall_passed = total > 0 and pass_rate >= min_rate
    offenders = sorted((r for r in results if not r["passed"]), key=_offender_sort_key, reverse=True)[:top_k_i]

    return {
        "gate": "head_contamination_audit",
        "total": total,
        "passed_count": passed_count,
        "failed_count": failed_count,
        "pass_rate": round(pass_rate, 6),
        "min_pass_rate": min_rate,
        "passed": overall_passed,
        "pass": overall_passed,
        "reason_counts": dict(sorted(reason_counts.items())),
        "worst_offenders": offenders,
        "results": results,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Voice-tune head-contamination gate (pure stdlib)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_check = sub.add_parser("check", help="Check a single WAV file for pre-word head contamination")
    p_check.add_argument("wav", type=Path, help="Path to WAV file")
    p_check.add_argument("--first-word-onset-s", type=float, default=None, help="Aligned first-word onset in seconds")
    p_check.add_argument("--guard-ms", type=float, default=GUARD_MS, help="Guard window before word onset (ms)")
    p_check.add_argument(
        "--max-head-to-speech-db",
        type=float,
        default=MAX_HEAD_TO_SPEECH_DB,
        help="Maximum allowed head-to-speech RMS ratio (dB)",
    )
    p_check.add_argument("--out", type=Path, default=None, help="Optional JSON report output path")

    p_audit = sub.add_parser("audit", help="Batch-audit a render manifest (.json/.jsonl) or WAV directory")
    p_audit.add_argument("manifest", type=Path, help="Render manifest (.json/.jsonl) or directory of WAV files")
    p_audit.add_argument("--min-pass-rate", type=float, default=DEFAULT_MIN_PASS_RATE, help="Required pass rate [0, 1]")
    p_audit.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Max worst offenders to include")
    p_audit.add_argument("--guard-ms", type=float, default=GUARD_MS, help="Guard window before word onset (ms)")
    p_audit.add_argument(
        "--max-head-to-speech-db",
        type=float,
        default=MAX_HEAD_TO_SPEECH_DB,
        help="Maximum allowed head-to-speech RMS ratio (dB)",
    )
    p_audit.add_argument("--out", type=Path, default=None, help="Optional JSON report output path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.cmd == "check":
        try:
            samples, sr = read_wav_mono(args.wav)
            payload = detect_head_contamination(
                samples,
                sr,
                first_word_onset_s=args.first_word_onset_s,
                guard_ms=args.guard_ms,
                max_head_to_speech_db=args.max_head_to_speech_db,
            )
            payload["path"] = str(args.wav)
        except (ValueError, OSError) as exc:
            payload = {
                "gate": "head_contamination",
                "path": str(args.wav),
                "passed": False,
                "pass": False,
                "reason": "invalid_audio",
                "error": str(exc),
            }
    else:
        try:
            payload = audit_render_dir_heads(
                args.manifest,
                min_pass_rate=args.min_pass_rate,
                top_k=args.top_k,
                guard_ms=args.guard_ms,
                max_head_to_speech_db=args.max_head_to_speech_db,
            )
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            payload = {
                "gate": "head_contamination_audit",
                "passed": False,
                "pass": False,
                "reason": "invalid_manifest",
                "error": str(exc),
            }

    rendered = json.dumps(payload, indent=2, allow_nan=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        _sio.write_text_atomic(args.out, rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if payload.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
