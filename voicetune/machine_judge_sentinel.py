"""Machine-judge WORLD-vocoded must-lose sentinel and sliding mid-clip artifact tagger.

Pure Python standard library (zero external dependencies, zero numpy):

1. **WORLD-vocoded must-lose sentinel:** every machine-judge
   run must carry a degraded WORLD-vocoded sentinel row (e.g. ``world_vocoded``,
   ``world_roundtrip``, ``pitch_fp0``) beside the canary and its clean reference.
   Fails closed when the sentinel row is omitted, when its reference is missing,
   when scores are invalid, or when the sentinel fails to lose by ``min_loss_margin``.
2. **Sliding mid-clip artifact tagger:** scans overlapping
   sliding windows across the interior (mid-clip) of an utterance—in addition to
   head/tail edge regions—to detect mid-line clicks, breaths, and transient artifacts
   with exact window timestamps (``start_s``, ``end_s``, ``window_index``, ``kind``).
   Supports both raw mono waveforms and 40 ms tagger frame-probability sequences.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from voicetune import head_contamination_gate as hcg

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

SENTINEL_SCHEMA_VERSION = "machine_judge_sentinel.v1"
TAGGER_SCHEMA_VERSION = "sliding_window_tagger.v1"

WORLD_SENTINEL_KINDS: tuple[str, ...] = ("world_vocoded", "world_roundtrip", "pitch_fp0")
DEFAULT_MIN_LOSS_MARGIN = 0.05

DEFAULT_EDGE_S = 0.30
DEFAULT_WINDOW_S = 0.25
DEFAULT_HOP_S = 0.10
DEFAULT_SUBFRAME_MS = 10.0

FLOOR_DBFS = -120.0
MIN_SPEECH_DBFS = -60.0
VAD_REL_DB = 25.0
VAD_FLOOR_DBFS = -55.0

CLICK_PEAK_DBFS = -28.0
CLICK_CREST_DB = 11.0
CLICK_D2_FLOOR = 0.04
CLICK_D2_RATIO = 10.0
CLICK_MAX_SUBFRAMES = 3

BREATH_REL_SPEECH_DB = -32.0
BREATH_FLOOR_DBFS = -48.0
BREATH_MIN_ZCR = 0.18
BREATH_MAX_PERIODICITY = 0.45
BREATH_MAX_CREST_DB = 16.0
BREATH_MIN_COVERAGE = 0.40

TRANSIENT_REL_SPEECH_DB = -28.0
TRANSIENT_FLOOR_DBFS = -45.0
TRANSIENT_QUIET_REL_DB = -34.0
TRANSIENT_MAX_PERIODICITY = 0.45

SED_CLASS_KINDS: dict[str, str] = {
    "breath": "breath",
    "sigh": "breath",
    "sniff": "breath",
    "gasp": "breath",
    "lip_smack": "click",
    "cough": "transient",
    "throat_clear": "transient",
    "laugh": "transient",
    "yawn": "breath",
    "groan": "transient",
}


class MachineJudgeSentinelError(ValueError):
    """Fail-closed error raised when a machine-judge run fails its WORLD sentinel gate."""

    def __init__(self, message: str, *, report: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.report = report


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


def _try_finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name}: expected positive int, got {value!r}")
    return value


def _non_empty_str(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped if stripped else None


def _amp_to_dbfs(amp: float) -> float:
    if amp <= 1e-6:
        return FLOOR_DBFS
    return max(FLOOR_DBFS, 20.0 * math.log10(amp))


# ---------------------------------------------------------------- WORLD-vocoded must-lose sentinel


def is_world_sentinel_row(row: Mapping[str, Any]) -> bool:
    """Return True iff `row` explicitly declares a WORLD-vocoded must-lose sentinel."""
    if not isinstance(row, Mapping):
        return False
    role = (_non_empty_str(row.get("role")) or "").lower()
    sentinel_kind = (_non_empty_str(row.get("sentinel_kind")) or _non_empty_str(row.get("kind")) or "").lower()
    vocoder = (_non_empty_str(row.get("vocoder")) or "").lower()
    edit = (_non_empty_str(row.get("canary_edit")) or _non_empty_str(row.get("edit")) or "").lower()

    marked_sentinel = (
        role in ("sentinel", "must_lose_sentinel")
        or row.get("must_lose") is True
        or row.get("sentinel") is True
        or sentinel_kind in WORLD_SENTINEL_KINDS
    )
    is_world = vocoder == "world" or sentinel_kind in WORLD_SENTINEL_KINDS or edit in WORLD_SENTINEL_KINDS
    return marked_sentinel and is_world


def is_canary_row(row: Mapping[str, Any]) -> bool:
    """Return True if `row` is a non-sentinel canary row (e.g. tilt/pitch/level attack)."""
    if not isinstance(row, Mapping) or is_world_sentinel_row(row):
        return False
    role = (_non_empty_str(row.get("role")) or "").lower()
    if role == "canary" or row.get("canary") is True:
        return True
    edit = _non_empty_str(row.get("canary_edit"))
    return edit is not None and edit.lower() not in WORLD_SENTINEL_KINDS


def build_world_sentinel_row(
    reference_id: str,
    score: float,
    *,
    sentinel_id: str | None = None,
    score_key: str = "score",
    sentinel_kind: str = "world_vocoded",
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a canonical WORLD-vocoded must-lose sentinel row linked to `reference_id`."""
    ref = _non_empty_str(reference_id)
    if ref is None:
        raise ValueError("reference_id must be a non-empty string")
    key = _non_empty_str(score_key)
    if key is None:
        raise ValueError("score_key must be a non-empty string")
    kind = sentinel_kind.strip().lower()
    if kind not in WORLD_SENTINEL_KINDS:
        raise ValueError(f"sentinel_kind must be one of {WORLD_SENTINEL_KINDS}, got {sentinel_kind!r}")
    val = _finite(score, score_key)
    sid = _non_empty_str(sentinel_id) or f"{ref}~{kind}"
    row: dict[str, Any] = {
        "id": sid,
        "role": "must_lose_sentinel",
        "must_lose": True,
        "vocoder": "world",
        "sentinel_kind": kind,
        "reference_id": ref,
        key: val,
    }
    if extra:
        for k, v in extra.items():
            if k not in row:
                row[k] = v
    return row


def check_world_sentinel(
    rows: Sequence[Mapping[str, Any]],
    *,
    score_key: str = "score",
    higher_is_better: bool = True,
    min_loss_margin: float = DEFAULT_MIN_LOSS_MARGIN,
    max_sentinel_score: float | None = None,
    require_canary: bool = False,
) -> dict[str, Any]:
    """Verify a machine-judge run carries a WORLD-vocoded must-lose sentinel that loses cleanly.

    Fails closed when:
    - `rows` is empty or contains non-mapping / duplicate-id rows;
    - no WORLD-vocoded must-lose sentinel row is present;
    - `require_canary=True` and no canary row is present beside the sentinel;
    - a sentinel omits its reference or references an unknown/sentinel row;
    - either sentinel or reference score is missing or non-finite;
    - a sentinel row is marked winning/passing (`won`, `selected`, `pass`, `passed`);
    - the sentinel beats, ties, or fails to lose to its reference by at least `min_loss_margin`;
    - `max_sentinel_score` is set and the sentinel breaches that ceiling.
    """
    key = _non_empty_str(score_key)
    if key is None:
        raise ValueError("score_key must be a non-empty string")
    margin_min = _finite(min_loss_margin, "min_loss_margin", lo=0.0)
    ceiling = None if max_sentinel_score is None else _finite(max_sentinel_score, "max_sentinel_score")

    def _fail_report(
        code: str,
        reasons: list[str],
        *,
        sentinel_count: int = 0,
        canary_count: int = 0,
        checked_pairs: list[dict[str, Any]] | None = None,
        failing_sentinels: list[str] | None = None,
    ) -> dict[str, Any]:
        return {
            "schema_version": SENTINEL_SCHEMA_VERSION,
            "gate": "world_vocoded_sentinel",
            "pass": False,
            "passed": False,
            "refusal_code": code,
            "score_key": key,
            "higher_is_better": higher_is_better,
            "min_loss_margin": margin_min,
            "max_sentinel_score": ceiling,
            "require_canary": require_canary,
            "sentinel_count": sentinel_count,
            "canary_count": canary_count,
            "checked_pairs": checked_pairs or [],
            "failing_sentinels": failing_sentinels or [],
            "reasons": reasons,
        }

    if not rows:
        return _fail_report("empty_run", ["machine-judge run contains zero rows"])

    by_id: dict[str, Mapping[str, Any]] = {}
    sentinel_rows: list[Mapping[str, Any]] = []
    sentinel_ids: set[str] = set()
    canary_count = 0

    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            return _fail_report("invalid_row", [f"rows[{idx}]: expected mapping, got {type(row).__name__}"])
        row_id = _non_empty_str(row.get("id"))
        if row_id is None:
            return _fail_report("invalid_row", [f"rows[{idx}]: missing non-empty 'id'"])
        if row_id in by_id or row_id in sentinel_ids:
            return _fail_report("duplicate_row_id", [f"rows[{idx}]: duplicate row id {row_id!r}"])
        if is_world_sentinel_row(row):
            sentinel_rows.append(row)
            sentinel_ids.add(row_id)
        else:
            by_id[row_id] = row
            if is_canary_row(row):
                canary_count += 1

    if not sentinel_rows:
        return _fail_report(
            "missing_world_sentinel",
            ["machine-judge run omitted required WORLD-vocoded must-lose sentinel row"],
            sentinel_count=0,
            canary_count=canary_count,
        )

    if require_canary and canary_count == 0:
        return _fail_report(
            "missing_canary",
            ["machine-judge run omitted canary row beside WORLD-vocoded sentinel"],
            sentinel_count=len(sentinel_rows),
            canary_count=0,
        )

    checked_pairs: list[dict[str, Any]] = []
    failing_sentinels: list[str] = []
    reasons: list[str] = []
    first_code: str | None = None

    def _note_code(code: str) -> None:
        nonlocal first_code
        if first_code is None:
            first_code = code

    for srow in sentinel_rows:
        sid = str(srow["id"]).strip()
        ref_id = (
            _non_empty_str(srow.get("reference_id"))
            or _non_empty_str(srow.get("canary_of"))
            or _non_empty_str(srow.get("source_id"))
        )
        pair_reasons: list[str] = []
        sent_score = _try_finite(srow.get(key))
        ref_score: float | None = None

        if ref_id is None:
            _note_code("missing_sentinel_reference")
            pair_reasons.append(f"sentinel {sid!r}: missing reference_id / canary_of / source_id")
        elif ref_id in sentinel_ids:
            _note_code("invalid_sentinel_reference")
            pair_reasons.append(f"sentinel {sid!r}: reference {ref_id!r} cannot be another sentinel")
        elif ref_id in by_id:
            ref_score = _try_finite(by_id[ref_id].get(key))
            if ref_score is None:
                _note_code("invalid_score")
                pair_reasons.append(f"sentinel {sid!r}: reference {ref_id!r} missing finite {key!r}")
        elif "reference_score" in srow:
            ref_score = _try_finite(srow.get("reference_score"))
            if ref_score is None:
                _note_code("invalid_score")
                pair_reasons.append(f"sentinel {sid!r}: non-finite inline reference_score")
        else:
            _note_code("missing_sentinel_reference")
            pair_reasons.append(f"sentinel {sid!r}: reference row {ref_id!r} not found in run")

        if sent_score is None:
            _note_code("invalid_score")
            pair_reasons.append(f"sentinel {sid!r}: missing finite {key!r}")

        for flag_key in ("won", "selected", "pass", "passed"):
            if srow.get(flag_key) is True:
                _note_code("sentinel_marked_winner")
                pair_reasons.append(f"sentinel {sid!r}: must-lose sentinel marked {flag_key}=True")

        loss_margin: float | None = None
        if sent_score is not None and ref_score is not None:
            loss_margin = (ref_score - sent_score) if higher_is_better else (sent_score - ref_score)
            if loss_margin <= 0.0:
                _note_code("sentinel_failed_to_lose")
                pair_reasons.append(
                    f"sentinel {sid!r} did not lose to reference {ref_id!r}: "
                    f"sentinel={sent_score:.4f}, reference={ref_score:.4f} (loss_margin={loss_margin:.4f})"
                )
            elif loss_margin < margin_min:
                _note_code("sentinel_margin_too_small")
                pair_reasons.append(
                    f"sentinel {sid!r} loss margin {loss_margin:.4f} < required {margin_min:.4f} "
                    f"vs reference {ref_id!r}"
                )

        if ceiling is not None and sent_score is not None:
            breached = sent_score >= ceiling if higher_is_better else sent_score <= ceiling
            if breached:
                _note_code("sentinel_above_ceiling")
                pair_reasons.append(f"sentinel {sid!r} score {sent_score:.4f} breached ceiling {ceiling:.4f}")

        lost = not pair_reasons
        if not lost:
            failing_sentinels.append(sid)
            reasons.extend(pair_reasons)
        checked_pairs.append(
            {
                "sentinel_id": sid,
                "reference_id": ref_id,
                "sentinel_score": sent_score,
                "reference_score": ref_score,
                "loss_margin": None if loss_margin is None else round(loss_margin, 6),
                "min_loss_margin": margin_min,
                "lost": lost,
                "reasons": pair_reasons,
            }
        )

    passed = not failing_sentinels
    return {
        "schema_version": SENTINEL_SCHEMA_VERSION,
        "gate": "world_vocoded_sentinel",
        "pass": passed,
        "passed": passed,
        "refusal_code": None if passed else first_code,
        "score_key": key,
        "higher_is_better": higher_is_better,
        "min_loss_margin": margin_min,
        "max_sentinel_score": ceiling,
        "require_canary": require_canary,
        "sentinel_count": len(sentinel_rows),
        "canary_count": canary_count,
        "checked_pairs": checked_pairs,
        "failing_sentinels": failing_sentinels,
        "reasons": reasons,
    }


def enforce_world_sentinel(
    rows: Sequence[Mapping[str, Any]],
    *,
    score_key: str = "score",
    higher_is_better: bool = True,
    min_loss_margin: float = DEFAULT_MIN_LOSS_MARGIN,
    max_sentinel_score: float | None = None,
    require_canary: bool = False,
) -> dict[str, Any]:
    """Fail-closed enforcement wrapper: raises `MachineJudgeSentinelError` unless sentinel passes."""
    report = check_world_sentinel(
        rows,
        score_key=score_key,
        higher_is_better=higher_is_better,
        min_loss_margin=min_loss_margin,
        max_sentinel_score=max_sentinel_score,
        require_canary=require_canary,
    )
    if not report["pass"]:
        detail = "; ".join(report["reasons"]) or str(report["refusal_code"])
        raise MachineJudgeSentinelError(
            f"WORLD sentinel gate refused machine-judge run ({report['refusal_code']}): {detail}",
            report=report,
        )
    return report


# ---------------------------------------------------------------- Sliding mid-clip artifact tagger


def build_sliding_windows(
    duration_s: float,
    *,
    edge_s: float = DEFAULT_EDGE_S,
    window_s: float = DEFAULT_WINDOW_S,
    hop_s: float = DEFAULT_HOP_S,
) -> list[dict[str, Any]]:
    """Build overlapping sliding windows covering the interior `[edge_s, duration_s - edge_s]`."""
    dur = _finite(duration_s, "duration_s", lo=0.0)
    edge = _finite(edge_s, "edge_s", lo=0.0)
    win = _finite(window_s, "window_s")
    hop = _finite(hop_s, "hop_s")
    if win <= 0.0:
        raise ValueError(f"window_s must be > 0, got {window_s}")
    if hop <= 0.0 or hop > win:
        raise ValueError(f"hop_s must be in (0, window_s], got hop_s={hop_s}, window_s={window_s}")

    interior_start = edge
    interior_end = dur - edge
    if interior_end <= interior_start + 1e-9:
        return []
    if interior_end - interior_start <= win + 1e-9:
        return [
            {
                "window_index": 0,
                "start_s": round(interior_start, 4),
                "end_s": round(interior_end, 4),
                "region": "mid",
            }
        ]

    windows: list[dict[str, Any]] = []
    pos = interior_start
    idx = 0
    while pos + win <= interior_end + 1e-9:
        windows.append(
            {
                "window_index": idx,
                "start_s": round(pos, 4),
                "end_s": round(min(pos + win, interior_end), 4),
                "region": "mid",
            }
        )
        idx += 1
        pos += hop
    if windows and windows[-1]["end_s"] < round(interior_end, 4) - 1e-6:
        tail_start = round(max(interior_start, interior_end - win), 4)
        tail_end = round(interior_end, 4)
        if tail_start > windows[-1]["start_s"] + 1e-6:
            windows.append(
                {
                    "window_index": idx,
                    "start_s": tail_start,
                    "end_s": tail_end,
                    "region": "mid",
                }
            )
    return windows


def _decimated_periodicity(seg: Sequence[float], sample_rate: int) -> float:
    """Estimate pitch periodicity in [0, 1] via boxcar-decimated normalized autocorrelation (70-400 Hz)."""
    n = len(seg)
    if n < 32:
        return 0.0
    decim = max(1, sample_rate // 4000)
    eff_sr = sample_rate / decim
    if decim == 1:
        ds = list(seg)
    else:
        inv = 1.0 / decim
        m = n // decim
        ds = [sum(seg[i * decim : (i + 1) * decim]) * inv for i in range(m)]
    if len(ds) < 32:
        return 0.0
    if len(ds) > 512:
        offset = (len(ds) - 512) // 2
        ds = ds[offset : offset + 512]
    mean = sum(ds) / len(ds)
    centered = [v - mean for v in ds]
    energy = sum(v * v for v in centered)
    if energy <= 1e-12:
        return 0.0

    min_lag = max(2, int(round(eff_sr / 400.0)))
    max_lag = min(len(centered) // 2, int(round(eff_sr / 70.0)))
    if min_lag >= max_lag:
        return 0.0

    best = 0.0
    total = len(centered)
    for lag in range(min_lag, max_lag + 1):
        span = total - lag
        dot = 0.0
        e1 = 0.0
        e2 = 0.0
        for i in range(span):
            a = centered[i]
            b = centered[i + lag]
            dot += a * b
            e1 += a * a
            e2 += b * b
        denom = math.sqrt(e1 * e2)
        if denom > 1e-12:
            corr = dot / denom
            if corr > best:
                best = corr
    return max(0.0, min(1.0, best))


def _window_features(
    seg: Sequence[float],
    sample_rate: int,
    subframe_ms: float,
) -> dict[str, Any]:
    n = len(seg)
    if n == 0:
        return {
            "rms_dbfs": FLOOR_DBFS,
            "peak_dbfs": FLOOR_DBFS,
            "crest_db": 0.0,
            "zcr": 0.0,
            "periodicity": 0.0,
            "d2_peak": 0.0,
            "d2_rms": 0.0,
            "d2_ratio": 0.0,
            "subframes": [],
        }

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
    rms = math.sqrt(sq_sum / n)
    rms_db = _amp_to_dbfs(rms)
    peak_db = _amp_to_dbfs(peak)
    crest_db = (peak_db - rms_db) if rms > 1e-6 else 0.0
    zcr = zcr_hits / max(n - 1, 1)

    d2_peak = 0.0
    d2_sq = 0.0
    if n >= 3:
        for i in range(1, n - 1):
            d2 = abs(seg[i + 1] - 2.0 * seg[i] + seg[i - 1])
            d2_sq += d2 * d2
            if d2 > d2_peak:
                d2_peak = d2
        d2_rms = math.sqrt(d2_sq / (n - 2))
    else:
        d2_rms = 0.0
    d2_ratio = d2_peak / max(d2_rms, 1e-6) if d2_peak > 0.0 else 0.0

    periodicity = _decimated_periodicity(seg, sample_rate)

    sub_len = max(1, int(round(sample_rate * subframe_ms / 1000.0)))
    subframes: list[dict[str, float]] = []
    for pos in range(0, n, sub_len):
        end = min(n, pos + sub_len)
        if end - pos < max(4, sub_len // 2):
            break
        sub = seg[pos:end]
        s_sq = 0.0
        s_peak = 0.0
        s_zcr = 0
        s_prev = sub[0]
        for v in sub:
            s_sq += v * v
            av = abs(v)
            if av > s_peak:
                s_peak = av
            if (s_prev < 0.0 <= v) or (s_prev >= 0.0 > v):
                s_zcr += 1
            s_prev = v
        s_rms = math.sqrt(s_sq / len(sub))
        s_rms_db = _amp_to_dbfs(s_rms)
        s_peak_db = _amp_to_dbfs(s_peak)
        subframes.append(
            {
                "rms_db": s_rms_db,
                "peak_db": s_peak_db,
                "crest_db": (s_peak_db - s_rms_db) if s_rms > 1e-6 else 0.0,
                "zcr": s_zcr / max(len(sub) - 1, 1),
            }
        )

    return {
        "rms_dbfs": round(rms_db, 3),
        "peak_dbfs": round(peak_db, 3),
        "crest_db": round(crest_db, 3),
        "zcr": round(zcr, 4),
        "periodicity": round(periodicity, 4),
        "d2_peak": round(d2_peak, 6),
        "d2_rms": round(d2_rms, 6),
        "d2_ratio": round(d2_ratio, 4),
        "subframes": subframes,
    }


def _classify_window(
    feats: Mapping[str, Any],
    *,
    window_index: int,
    start_s: float,
    end_s: float,
    region: str,
    speech_db: float,
    click_peak_dbfs: float,
    click_crest_db: float,
    click_d2_floor: float,
    click_d2_ratio: float,
    breath_min_zcr: float,
    breath_max_periodicity: float,
    breath_min_coverage: float,
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    subframes: list[dict[str, float]] = feats["subframes"]
    rms_db = float(feats["rms_dbfs"])
    peak_db = float(feats["peak_dbfs"])
    crest_db = float(feats["crest_db"])
    periodicity = float(feats["periodicity"])
    d2_peak = float(feats["d2_peak"])
    d2_ratio = float(feats["d2_ratio"])

    click_sub_hits = [sf for sf in subframes if sf["peak_db"] >= click_peak_dbfs and sf["crest_db"] >= click_crest_db]
    impulse_click = d2_peak >= click_d2_floor and d2_ratio >= click_d2_ratio and peak_db >= click_peak_dbfs
    subframe_click = (
        1 <= len(click_sub_hits) <= CLICK_MAX_SUBFRAMES and periodicity < 0.65 and peak_db >= click_peak_dbfs
    )
    if impulse_click or subframe_click:
        score = min(1.0, max(d2_ratio / (2.0 * click_d2_ratio), crest_db / 24.0))
        detail = (
            f"impulse spike d2_ratio={d2_ratio:.2f} peak={peak_db:.1f} dBFS"
            if impulse_click
            else f"short high-crest spike ({len(click_sub_hits)} subframes, peak={peak_db:.1f} dBFS)"
        )
        findings.append(
            {
                "window_index": window_index,
                "start_s": start_s,
                "end_s": end_s,
                "region": region,
                "kind": "click",
                "score": round(score, 4),
                "peak_dbfs": peak_db,
                "rms_dbfs": rms_db,
                "detail": detail,
            }
        )

    breath_floor = max(speech_db + BREATH_REL_SPEECH_DB, BREATH_FLOOR_DBFS)
    if subframes and rms_db >= breath_floor:
        breath_subs = [sf for sf in subframes if sf["rms_db"] >= breath_floor and sf["zcr"] >= breath_min_zcr]
        coverage = len(breath_subs) / len(subframes)
        if (
            coverage >= breath_min_coverage
            and periodicity <= breath_max_periodicity
            and crest_db <= BREATH_MAX_CREST_DB
        ):
            score = min(1.0, 0.5 * coverage + 0.5 * (1.0 - periodicity))
            findings.append(
                {
                    "window_index": window_index,
                    "start_s": start_s,
                    "end_s": end_s,
                    "region": region,
                    "kind": "breath",
                    "score": round(score, 4),
                    "peak_dbfs": peak_db,
                    "rms_dbfs": rms_db,
                    "detail": (
                        f"unvoiced breath noise zcr={feats['zcr']:.3f} "
                        f"periodicity={periodicity:.2f} coverage={coverage:.2f}"
                    ),
                }
            )

    if not findings and len(subframes) >= 5:
        active_bar = max(speech_db + TRANSIENT_REL_SPEECH_DB, TRANSIENT_FLOOR_DBFS)
        quiet_bar = max(speech_db + TRANSIENT_QUIET_REL_DB, FLOOR_DBFS + 20.0)
        active = [sf["rms_db"] >= active_bar for sf in subframes]
        active_ratio = sum(active) / len(subframes)
        bordered_quiet = subframes[0]["rms_db"] < quiet_bar and subframes[-1]["rms_db"] < quiet_bar
        if bordered_quiet and 0.10 <= active_ratio <= 0.45 and periodicity <= TRANSIENT_MAX_PERIODICITY:
            score = min(1.0, 0.5 + 0.5 * (1.0 - periodicity))
            findings.append(
                {
                    "window_index": window_index,
                    "start_s": start_s,
                    "end_s": end_s,
                    "region": region,
                    "kind": "transient",
                    "score": round(score, 4),
                    "peak_dbfs": peak_db,
                    "rms_dbfs": rms_db,
                    "detail": (
                        f"detached unvoiced transient burst active_ratio={active_ratio:.2f} "
                        f"periodicity={periodicity:.2f}"
                    ),
                }
            )

    return findings


def tag_sliding_windows(
    samples: Sequence[float | int],
    sample_rate: int,
    *,
    full_scale: float | None = None,
    edge_s: float = DEFAULT_EDGE_S,
    window_s: float = DEFAULT_WINDOW_S,
    hop_s: float = DEFAULT_HOP_S,
    subframe_ms: float = DEFAULT_SUBFRAME_MS,
    click_peak_dbfs: float = CLICK_PEAK_DBFS,
    click_crest_db: float = CLICK_CREST_DB,
    click_d2_floor: float = CLICK_D2_FLOOR,
    click_d2_ratio: float = CLICK_D2_RATIO,
    breath_min_zcr: float = BREATH_MIN_ZCR,
    breath_max_periodicity: float = BREATH_MAX_PERIODICITY,
    breath_min_coverage: float = BREATH_MIN_COVERAGE,
) -> dict[str, Any]:
    """Scan head/tail edges and overlapping mid-clip sliding windows for clicks, breaths, and transients."""
    sr = _positive_int(sample_rate, "sample_rate")
    edge = _finite(edge_s, "edge_s", lo=0.0)
    win = _finite(window_s, "window_s")
    hop = _finite(hop_s, "hop_s")
    sub_ms = _finite(subframe_ms, "subframe_ms", lo=2.0, hi=50.0)
    if win <= 0.0:
        raise ValueError(f"window_s must be > 0, got {window_s}")
    if hop <= 0.0 or hop > win:
        raise ValueError(f"hop_s must be in (0, window_s], got hop_s={hop_s}, window_s={window_s}")

    xs = hcg._normalize_samples(samples, full_scale)
    duration_s = len(xs) / sr
    frames = hcg._frame_metrics(xs, sr, sub_ms)
    speech_db = hcg._speech_rms_from_frames(frames, 0) if frames else FLOOR_DBFS

    edge_specs: list[tuple[int, float, float, str]] = []
    if edge > 0.0 and duration_s > 0.0:
        head_end = round(min(edge, duration_s), 4)
        edge_specs.append((-1, 0.0, head_end, "head"))
        tail_start = round(max(0.0, duration_s - edge), 4)
        edge_specs.append((-2, tail_start, round(duration_s, 4), "tail"))

    mid_specs = build_sliding_windows(duration_s, edge_s=edge, window_s=win, hop_s=hop)

    edge_findings: list[dict[str, Any]] = []
    for widx, s_s, e_s, region in edge_specs:
        i0 = max(0, min(len(xs), int(round(s_s * sr))))
        i1 = max(i0, min(len(xs), int(round(e_s * sr))))
        feats = _window_features(xs[i0:i1], sr, sub_ms)
        edge_findings.extend(
            _classify_window(
                feats,
                window_index=widx,
                start_s=s_s,
                end_s=e_s,
                region=region,
                speech_db=speech_db,
                click_peak_dbfs=click_peak_dbfs,
                click_crest_db=click_crest_db,
                click_d2_floor=click_d2_floor,
                click_d2_ratio=click_d2_ratio,
                breath_min_zcr=breath_min_zcr,
                breath_max_periodicity=breath_max_periodicity,
                breath_min_coverage=breath_min_coverage,
            )
        )

    windows_out: list[dict[str, Any]] = []
    mid_findings: list[dict[str, Any]] = []
    for spec in mid_specs:
        widx = int(spec["window_index"])
        s_s = float(spec["start_s"])
        e_s = float(spec["end_s"])
        i0 = max(0, min(len(xs), int(round(s_s * sr))))
        i1 = max(i0, min(len(xs), int(round(e_s * sr))))
        feats = _window_features(xs[i0:i1], sr, sub_ms)
        found = _classify_window(
            feats,
            window_index=widx,
            start_s=s_s,
            end_s=e_s,
            region="mid",
            speech_db=speech_db,
            click_peak_dbfs=click_peak_dbfs,
            click_crest_db=click_crest_db,
            click_d2_floor=click_d2_floor,
            click_d2_ratio=click_d2_ratio,
            breath_min_zcr=breath_min_zcr,
            breath_max_periodicity=breath_max_periodicity,
            breath_min_coverage=breath_min_coverage,
        )
        mid_findings.extend(found)
        windows_out.append(
            {
                "window_index": widx,
                "start_s": s_s,
                "end_s": e_s,
                "region": "mid",
                "rms_dbfs": feats["rms_dbfs"],
                "peak_dbfs": feats["peak_dbfs"],
                "crest_db": feats["crest_db"],
                "zcr": feats["zcr"],
                "periodicity": feats["periodicity"],
                "d2_ratio": feats["d2_ratio"],
                "flagged": bool(found),
                "kinds": sorted({f["kind"] for f in found}),
            }
        )

    findings = sorted(
        [*edge_findings, *mid_findings],
        key=lambda f: (f["start_s"], f["window_index"], f["kind"]),
    )
    reasons = [
        f"{f['region']}[{f['window_index']}] {f['start_s']:.3f}-{f['end_s']:.3f}s: {f['kind']} ({f['detail']})"
        for f in findings
    ]
    passed = not findings
    return {
        "schema_version": TAGGER_SCHEMA_VERSION,
        "gate": "sliding_window_artifact_tagger",
        "pass": passed,
        "passed": passed,
        "edge_only_pass": not edge_findings,
        "mid_clip_caught": bool(mid_findings),
        "duration_s": round(duration_s, 4),
        "sample_rate": sr,
        "edge_s": edge,
        "window_s": win,
        "hop_s": hop,
        "speech_rms_dbfs": round(speech_db, 3),
        "windows_scanned": len(windows_out),
        "windows": windows_out,
        "edge_findings": edge_findings,
        "mid_findings": mid_findings,
        "findings": findings,
        "reasons": reasons,
    }


def tag_wav_sliding_windows(
    path: Path | str,
    *,
    edge_s: float = DEFAULT_EDGE_S,
    window_s: float = DEFAULT_WINDOW_S,
    hop_s: float = DEFAULT_HOP_S,
    **kwargs: Any,
) -> dict[str, Any]:
    """Load an uncompressed PCM WAV and run `tag_sliding_windows`."""
    samples, sr = hcg.read_wav_mono(path)
    report = tag_sliding_windows(samples, sr, edge_s=edge_s, window_s=window_s, hop_s=hop_s, **kwargs)
    report["file"] = Path(path).name
    return report


def scan_frame_probs_sliding_windows(
    frame_probs: Sequence[Sequence[float]],
    classes: Sequence[str],
    thresholds: Mapping[str, float] | Sequence[float],
    *,
    frame_s: float = 0.04,
    edge_s: float = DEFAULT_EDGE_S,
    window_s: float = 0.28,
    hop_s: float = 0.12,
    class_kinds: Mapping[str, str] = SED_CLASS_KINDS,
) -> dict[str, Any]:
    """Scan SED frame-probability matrices across head/tail edges and overlapping mid-clip windows (pure stdlib)."""
    if not frame_probs:
        raise ValueError("frame_probs must not be empty")
    if not classes:
        raise ValueError("classes must not be empty")
    f_step = _finite(frame_s, "frame_s")
    if f_step <= 0.0:
        raise ValueError(f"frame_s must be > 0, got {frame_s}")

    n_classes = len(classes)
    if isinstance(thresholds, Mapping):
        thr_vec = [_finite(thresholds.get(c, 0.5), f"thresholds[{c!r}]", lo=0.0) for c in classes]
    else:
        if len(thresholds) != n_classes:
            raise ValueError(f"thresholds length {len(thresholds)} != classes length {n_classes}")
        thr_vec = [_finite(v, f"thresholds[{i}]", lo=0.0) for i, v in enumerate(thresholds)]

    grid: list[list[float]] = []
    for t_idx, row in enumerate(frame_probs):
        if len(row) != n_classes:
            raise ValueError(f"frame_probs[{t_idx}] length {len(row)} != classes length {n_classes}")
        grid.append([_finite(v, f"frame_probs[{t_idx}][{c}]", lo=0.0, hi=1.0) for c, v in enumerate(row)])

    n_frames = len(grid)
    duration_s = n_frames * f_step
    target_indices = [(i, c, class_kinds[c]) for i, c in enumerate(classes) if c in class_kinds]

    def _scan_slice(widx: int, start_s: float, end_s: float, region: str) -> list[dict[str, Any]]:
        lo = max(0, min(n_frames, int(math.floor(start_s / f_step + 1e-9))))
        hi = max(lo, min(n_frames, int(math.ceil(end_s / f_step - 1e-9))))
        if hi <= lo:
            return []
        hits: list[dict[str, Any]] = []
        for ci, label, kind in target_indices:
            peak_p = max(grid[t][ci] for t in range(lo, hi))
            if peak_p > thr_vec[ci]:
                hits.append(
                    {
                        "window_index": widx,
                        "start_s": round(start_s, 4),
                        "end_s": round(end_s, 4),
                        "region": region,
                        "kind": kind,
                        "label": label,
                        "prob": round(peak_p, 4),
                        "threshold": thr_vec[ci],
                    }
                )
        return hits

    edge_findings: list[dict[str, Any]] = []
    if edge_s > 0.0:
        edge_findings.extend(_scan_slice(-1, 0.0, min(edge_s, duration_s), "head"))
        edge_findings.extend(_scan_slice(-2, max(0.0, duration_s - edge_s), duration_s, "tail"))

    mid_specs = build_sliding_windows(duration_s, edge_s=edge_s, window_s=window_s, hop_s=hop_s)
    mid_findings: list[dict[str, Any]] = []
    for spec in mid_specs:
        mid_findings.extend(_scan_slice(int(spec["window_index"]), float(spec["start_s"]), float(spec["end_s"]), "mid"))

    findings = sorted(
        [*edge_findings, *mid_findings],
        key=lambda f: (f["start_s"], f["window_index"], f["kind"], f["label"]),
    )
    passed = not findings
    return {
        "schema_version": TAGGER_SCHEMA_VERSION,
        "gate": "sliding_window_sed_tagger",
        "pass": passed,
        "passed": passed,
        "edge_only_pass": not edge_findings,
        "mid_clip_caught": bool(mid_findings),
        "duration_s": round(duration_s, 4),
        "frame_s": f_step,
        "edge_s": edge_s,
        "window_s": window_s,
        "hop_s": hop_s,
        "windows_scanned": len(mid_specs),
        "edge_findings": edge_findings,
        "mid_findings": mid_findings,
        "findings": findings,
    }


def _load_rows(path: Path) -> list[dict[str, Any]]:
    raw = _sio.read_text_safe(path, encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("[") or raw.startswith("{"):
        parsed = json.loads(raw, parse_constant=_sio.reject_nonfinite)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict) and isinstance(parsed.get("rows"), list):
            return parsed["rows"]
        raise ValueError("JSON input must be a list of rows or {'rows': [...]}")
    return [json.loads(line, parse_constant=_sio.reject_nonfinite) for line in raw.splitlines() if line.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="WORLD must-lose sentinel gate and sliding mid-clip artifact tagger.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("sentinel", help="Validate a machine-judge run JSON/JSONL carries a losing WORLD sentinel.")
    sp.add_argument("rows", type=Path, help="Path to JSON or JSONL machine-judge rows.")
    sp.add_argument("--score-key", default="score")
    sp.add_argument("--lower-is-better", action="store_true")
    sp.add_argument("--min-loss-margin", type=float, default=DEFAULT_MIN_LOSS_MARGIN)
    sp.add_argument("--max-sentinel-score", type=float, default=None)
    sp.add_argument("--require-canary", action="store_true")

    tp = sub.add_parser("tag-windows", help="Scan a WAV across head/tail edges and overlapping mid-clip windows.")
    tp.add_argument("wav", type=Path, help="Path to uncompressed PCM WAV file.")
    tp.add_argument("--edge-s", type=float, default=DEFAULT_EDGE_S)
    tp.add_argument("--window-s", type=float, default=DEFAULT_WINDOW_S)
    tp.add_argument("--hop-s", type=float, default=DEFAULT_HOP_S)

    args = ap.parse_args(argv)
    if args.cmd == "sentinel":
        rows = _load_rows(args.rows)
        report = check_world_sentinel(
            rows,
            score_key=args.score_key,
            higher_is_better=not args.lower_is_better,
            min_loss_margin=args.min_loss_margin,
            max_sentinel_score=args.max_sentinel_score,
            require_canary=args.require_canary,
        )
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if report["pass"] else 1

    report = tag_wav_sliding_windows(args.wav, edge_s=args.edge_s, window_s=args.window_s, hop_s=args.hop_s)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
