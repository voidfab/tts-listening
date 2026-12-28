"""Mood-projected and EQ-matched speaker identity columns (pure Python + numpy).

Offline, zero-model-load helpers for speaker similarity that does not punish mood:
- DDSESC-style orthogonal mood-subspace projection (`spk_sim_mood_proj`).
- Ubisoft La Forge-style long-term spectral EQ matching (`spk_sim_eq_match`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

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

COL_RAW = "spk_sim"
COL_MOOD_PROJ = "spk_sim_mood_proj"
COL_EQ_MATCH = "spk_sim_eq_match"

DEFAULT_ENERGY = 0.8
DEFAULT_K_CAP = 6
DEFAULT_EQ_BANDS = 16
DEFAULT_F_LOW = 100.0
DEFAULT_TOP_SHARE = 0.95
DEFAULT_EQ_POWER = 1.0
DEFAULT_NPERSEG = 1024
DEFAULT_GAIN_CLIP_DB = 24.0
DEFAULT_MIN_COS = 0.60
_MAX_GAIN_CLIP_DB = 120.0
_MAX_EQ_POWER = 100.0

_EPS_POWER = 1e-30
_MODE_COLUMNS: dict[str, tuple[str, ...]] = {
    "raw": (COL_RAW, "identity", "ecapa_cos"),
    "mood_proj": (COL_MOOD_PROJ, "identity_proj"),
    "eq_match": (COL_EQ_MATCH, "identity_eq_match"),
}
_FALLBACK_COLUMNS: tuple[str, ...] = (COL_RAW, "identity", "ecapa_cos")


def _finite_float(value: object, name: str, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name}: expected finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name}: expected finite number, got {value!r}")
    if lo is not None and out < lo:
        raise ValueError(f"{name}: expected >= {lo}, got {out}")
    if hi is not None and out > hi:
        raise ValueError(f"{name}: expected <= {hi}, got {out}")
    return out


def _pos_int(value: object, name: str, lo: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name}: expected int >= {lo}, got {value!r}")
    out = int(value)
    if out < lo:
        raise ValueError(f"{name}: expected int >= {lo}, got {value!r}")
    return out


def _check_sample_rate(sample_rate: object, ref_sample_rate: object | None = None) -> int:
    sr = _pos_int(sample_rate, "sample_rate", lo=1)
    if ref_sample_rate is not None:
        ref_sr = _pos_int(ref_sample_rate, "ref_sample_rate", lo=1)
        if ref_sr != sr:
            raise ValueError(f"sample_rate mismatch: test={sr} Hz vs reference={ref_sr} Hz")
    return sr


def _has_ac_energy(signal: np.ndarray) -> bool:
    centered = signal - float(np.mean(signal))
    return float(np.mean(centered * centered)) > _EPS_POWER


def _finite_array(x: Any, name: str, *, ndim: int | tuple[int, ...] | None = None) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        raise ValueError(f"{name}: must not be empty")
    if ndim is not None:
        allowed = (ndim,) if isinstance(ndim, int) else ndim
        if arr.ndim not in allowed:
            raise ValueError(f"{name}: expected ndim in {allowed}, got {arr.ndim}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: contains non-finite values")
    return arr


def unit_normalize(x: np.ndarray) -> np.ndarray:
    arr = _finite_array(x, "x", ndim=(1, 2))
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    if np.any(norms <= 0.0):
        raise ValueError("x: zero-norm vector cannot be normalized")
    return arr / norms


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray | float:
    ua = unit_normalize(a)
    ub = unit_normalize(b)
    if ua.shape[-1] != ub.shape[-1]:
        raise ValueError(f"dimension mismatch: {ua.shape[-1]} vs {ub.shape[-1]}")
    dots = np.clip(ua @ ub.T if ua.ndim == 2 and ub.ndim == 2 else ua @ ub, -1.0, 1.0)
    return float(dots) if np.ndim(dots) == 0 else dots


def fit_mood_subspace(
    mood_means: Mapping[str, np.ndarray],
    bare_mean: np.ndarray,
    *,
    energy: float = DEFAULT_ENERGY,
    k_cap: int = DEFAULT_K_CAP,
) -> np.ndarray:
    if not mood_means:
        raise ValueError("mood_means must not be empty")
    en = _finite_float(energy, "energy", lo=1e-9, hi=1.0)
    cap = _pos_int(k_cap, "k_cap", lo=1)
    bare = _finite_array(bare_mean, "bare_mean", ndim=1)
    diffs: list[np.ndarray] = []
    for mood in sorted(mood_means):
        m = _finite_array(mood_means[mood], f"mood_means[{mood!r}]", ndim=1)
        if m.shape != bare.shape:
            raise ValueError(f"mood_means[{mood!r}] dim {m.shape[0]} != bare_mean dim {bare.shape[0]}")
        diffs.append(m - bare)
    mat = np.stack(diffs, axis=0)
    _, s, vt = np.linalg.svd(mat, full_matrices=False)
    s2 = s * s
    total = float(s2.sum())
    if total <= 1e-300:
        return np.zeros((bare.shape[0], 0), dtype=np.float64)
    share = np.cumsum(s2) / total
    k = min(int(np.searchsorted(share, en - 1e-12) + 1), cap, len(s))
    return vt[:k].T.copy()


def fit_voice_mood_subspace(
    takes: Sequence[Mapping[str, Any]],
    bare: Sequence[Mapping[str, Any]],
    *,
    voice: str,
    energy: float = DEFAULT_ENERGY,
    k_cap: int = DEFAULT_K_CAP,
    voice_key: str = "voice",
    mood_key: str = "mood",
    emb_key: str = "emb",
) -> tuple[np.ndarray, np.ndarray]:
    bare_vecs = [unit_normalize(b[emb_key]) for b in bare if b.get(voice_key) == voice]
    if not bare_vecs:
        raise ValueError(f"no bare embeddings for voice {voice!r}")
    bare_mean = np.mean(np.stack(bare_vecs, axis=0), axis=0)
    by_mood: dict[str, list[np.ndarray]] = {}
    for row in takes:
        if row.get(voice_key) != voice:
            continue
        mood = row.get(mood_key)
        if not isinstance(mood, str) or not mood:
            raise ValueError(f"take for voice {voice!r} missing mood")
        by_mood.setdefault(mood, []).append(unit_normalize(row[emb_key]))
    if not by_mood:
        raise ValueError(f"no mood takes for voice {voice!r}")
    mood_means = {m: np.mean(np.stack(vs, axis=0), axis=0) for m, vs in by_mood.items()}
    basis = fit_mood_subspace(mood_means, bare_mean, energy=energy, k_cap=k_cap)
    return basis, bare_mean


def project_out_subspace(x: np.ndarray, basis: np.ndarray) -> np.ndarray:
    arr = _finite_array(x, "x", ndim=(1, 2))
    u = np.asarray(basis, dtype=np.float64)
    if u.ndim != 2 or u.shape[0] != arr.shape[-1]:
        raise ValueError(f"basis shape {u.shape} incompatible with x dim {arr.shape[-1]}")
    if u.shape[1] == 0:
        return arr.copy()
    if not np.all(np.isfinite(u)):
        raise ValueError("basis: contains non-finite values")
    return arr - (arr @ u) @ u.T


def mood_projected_cosine(emb: np.ndarray, ref: np.ndarray, basis: np.ndarray) -> np.ndarray | float:
    pe = project_out_subspace(unit_normalize(emb), basis)
    pr = project_out_subspace(unit_normalize(ref), basis)
    return cosine_similarity(pe, pr)


def attach_mood_proj_column(
    rows: Sequence[Mapping[str, Any]],
    embeddings: Mapping[str, np.ndarray],
    *,
    bare_centroids: Mapping[str, np.ndarray],
    subspaces: Mapping[str, np.ndarray],
    id_key: str = "id",
    voice_key: str = "voice",
    col: str = COL_MOOD_PROJ,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        rid = row.get(id_key)
        voice = row.get(voice_key)
        if rid in embeddings and voice in bare_centroids and voice in subspaces:
            score = mood_projected_cosine(embeddings[rid], bare_centroids[voice], subspaces[voice])
            item[col] = round(float(score), 6)
        else:
            item[col] = None
        out.append(item)
    return out


def log_band_edges(
    sample_rate: int,
    bands: int = DEFAULT_EQ_BANDS,
    *,
    f_low: float = DEFAULT_F_LOW,
    top_share: float = DEFAULT_TOP_SHARE,
) -> np.ndarray:
    sr = _pos_int(sample_rate, "sample_rate", lo=1)
    n_bands = _pos_int(bands, "bands", lo=1)
    lo = _finite_float(f_low, "f_low", lo=1e-3)
    share = _finite_float(top_share, "top_share", lo=1e-3, hi=1.0)
    hi = share * (sr / 2.0)
    if lo >= hi:
        raise ValueError(f"f_low ({lo}) must be < top_share * fs / 2 ({hi})")
    return np.geomspace(lo, hi, n_bands + 1)


def welch_psd(
    signal: np.ndarray,
    sample_rate: int,
    *,
    nperseg: int = DEFAULT_NPERSEG,
) -> tuple[np.ndarray, np.ndarray]:
    x = _finite_array(signal, "signal", ndim=1)
    sr = _pos_int(sample_rate, "sample_rate", lo=1)
    seg = min(_pos_int(nperseg, "nperseg", lo=2), len(x))
    step = max(1, seg // 2)
    win = np.hanning(seg) if seg > 1 else np.ones(1, dtype=np.float64)
    win_energy = float(np.sum(win * win))
    if win_energy <= 0.0:
        win = np.ones(seg, dtype=np.float64)
        win_energy = float(seg)
    starts = range(0, len(x) - seg + 1, step)
    acc: np.ndarray | None = None
    count = 0
    for st in starts:
        frame = x[st : st + seg]
        frame = frame - float(np.mean(frame))
        spec = np.fft.rfft(frame * win)
        pwr = (spec.real * spec.real + spec.imag * spec.imag) / (sr * win_energy)
        acc = pwr if acc is None else acc + pwr
        count += 1
    assert acc is not None and count > 0
    psd = acc / count
    if seg % 2 == 0:
        if len(psd) > 2:
            psd[1:-1] *= 2.0
    elif len(psd) > 1:
        psd[1:] *= 2.0
    freqs = np.fft.rfftfreq(seg, d=1.0 / sr)
    return freqs, psd


def band_levels_db(
    signal: np.ndarray,
    sample_rate: int,
    *,
    bands: int = DEFAULT_EQ_BANDS,
    f_low: float = DEFAULT_F_LOW,
    top_share: float = DEFAULT_TOP_SHARE,
    nperseg: int = DEFAULT_NPERSEG,
) -> np.ndarray:
    freqs, psd = welch_psd(signal, sample_rate, nperseg=nperseg)
    edges = log_band_edges(sample_rate, bands, f_low=f_low, top_share=top_share)
    out = np.empty(len(edges) - 1, dtype=np.float64)
    for i in range(len(out)):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if np.any(mask):
            val = float(psd[mask].mean())
        else:
            center = math.sqrt(float(edges[i] * edges[i + 1]))
            val = float(np.interp(center, freqs, psd))
        out[i] = 10.0 * math.log10(max(val, _EPS_POWER))
    return out


def eq_gains_db(
    test: np.ndarray,
    reference: np.ndarray,
    sample_rate: int,
    *,
    ref_sample_rate: int | None = None,
    bands: int = DEFAULT_EQ_BANDS,
    power: float = DEFAULT_EQ_POWER,
    gain_clip_db: float = DEFAULT_GAIN_CLIP_DB,
    f_low: float = DEFAULT_F_LOW,
    top_share: float = DEFAULT_TOP_SHARE,
    nperseg: int = DEFAULT_NPERSEG,
) -> np.ndarray:
    sr = _check_sample_rate(sample_rate, ref_sample_rate)
    x = _finite_array(test, "test", ndim=1)
    ref = _finite_array(reference, "reference", ndim=1)
    n_bands = _pos_int(bands, "bands", lo=1)
    pw = _finite_float(power, "power", lo=0.0, hi=_MAX_EQ_POWER)
    clip = _finite_float(gain_clip_db, "gain_clip_db", lo=0.0, hi=_MAX_GAIN_CLIP_DB)
    log_band_edges(sr, n_bands, f_low=f_low, top_share=top_share)
    _pos_int(nperseg, "nperseg", lo=2)
    if not _has_ac_energy(x) or not _has_ac_energy(ref):
        return np.zeros(n_bands, dtype=np.float64)
    ref_db = band_levels_db(ref, sr, bands=n_bands, f_low=f_low, top_share=top_share, nperseg=nperseg)
    tst_db = band_levels_db(x, sr, bands=n_bands, f_low=f_low, top_share=top_share, nperseg=nperseg)
    return np.clip(pw * (ref_db - tst_db), -clip, clip)


def _interpolate_band_gains_linear(
    freqs_hz: np.ndarray,
    edges: np.ndarray,
    gains_db: np.ndarray,
) -> np.ndarray:
    centers = np.sqrt(edges[:-1] * edges[1:])
    min_f = min(1.0, float(centers[0]))
    log_f = np.log(np.maximum(freqs_hz, min_f))
    gain_db = np.interp(log_f, np.log(centers), gains_db)
    gain_lin = np.power(10.0, gain_db / 20.0)
    gain_lin = np.where(freqs_hz <= 0.0, 1.0, gain_lin)
    return gain_lin


def eq_match_audio(
    test: np.ndarray,
    reference: np.ndarray,
    sample_rate: int,
    *,
    ref_sample_rate: int | None = None,
    bands: int = DEFAULT_EQ_BANDS,
    power: float = DEFAULT_EQ_POWER,
    gain_clip_db: float = DEFAULT_GAIN_CLIP_DB,
    f_low: float = DEFAULT_F_LOW,
    top_share: float = DEFAULT_TOP_SHARE,
    nperseg: int = DEFAULT_NPERSEG,
) -> np.ndarray:
    sr = _check_sample_rate(sample_rate, ref_sample_rate)
    x = _finite_array(test, "test", ndim=1)
    ref = _finite_array(reference, "reference", ndim=1)
    gains = eq_gains_db(
        x,
        ref,
        sr,
        bands=bands,
        power=power,
        gain_clip_db=gain_clip_db,
        f_low=f_low,
        top_share=top_share,
        nperseg=nperseg,
    )
    if not _has_ac_energy(x) or not _has_ac_energy(ref) or not np.any(gains):
        return x.copy()
    edges = log_band_edges(sr, bands, f_low=f_low, top_share=top_share)
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sr)
    gain_lin = _interpolate_band_gains_linear(freqs, edges, gains)
    spec = np.fft.rfft(x)
    return np.fft.irfft(spec * gain_lin, n=len(x))


def eq_match_spectrum(
    test_spec: np.ndarray,
    reference_spec: np.ndarray,
    freqs_hz: np.ndarray,
    *,
    bands: int = DEFAULT_EQ_BANDS,
    power: float = DEFAULT_EQ_POWER,
    gain_clip_db: float = DEFAULT_GAIN_CLIP_DB,
    f_low: float = DEFAULT_F_LOW,
    top_share: float = DEFAULT_TOP_SHARE,
) -> np.ndarray:
    tst = _finite_array(test_spec, "test_spec", ndim=(1, 2))
    ref = _finite_array(reference_spec, "reference_spec", ndim=(1, 2))
    freqs = _finite_array(freqs_hz, "freqs_hz", ndim=1)
    if np.any(tst < 0.0) or np.any(ref < 0.0):
        raise ValueError("magnitude spectra must be non-negative")
    if tst.shape[-1] != len(freqs) or ref.shape[-1] != len(freqs):
        raise ValueError("spectrum frequency axis must match freqs_hz length")
    if np.any(freqs < 0.0) or (len(freqs) > 1 and np.any(np.diff(freqs) < 0.0)):
        raise ValueError("freqs_hz must be non-negative and non-decreasing")
    if float(freqs[-1]) <= 0.0:
        raise ValueError("freqs_hz must reach a positive frequency")
    pw = _finite_float(power, "power", lo=0.0, hi=_MAX_EQ_POWER)
    clip = _finite_float(gain_clip_db, "gain_clip_db", lo=0.0, hi=_MAX_GAIN_CLIP_DB)
    n_bands = _pos_int(bands, "bands", lo=1)
    lo = _finite_float(f_low, "f_low", lo=1e-3)
    share = _finite_float(top_share, "top_share", lo=1e-3, hi=1.0)
    hi = share * float(freqs[-1])
    if lo >= hi:
        raise ValueError(f"f_low ({lo}) must be < top_share * max_freq ({hi})")
    edges = np.geomspace(lo, hi, n_bands + 1)

    tst_pow = np.mean(tst * tst, axis=0) if tst.ndim == 2 else tst * tst
    ref_pow = np.mean(ref * ref, axis=0) if ref.ndim == 2 else ref * ref
    if float(np.max(tst_pow)) <= _EPS_POWER or float(np.max(ref_pow)) <= _EPS_POWER:
        return tst.copy()
    gains = np.zeros(n_bands, dtype=np.float64)
    has_bins = np.zeros(n_bands, dtype=bool)
    for i in range(n_bands):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if np.any(mask):
            t_db = 10.0 * math.log10(max(float(tst_pow[mask].mean()), _EPS_POWER))
            r_db = 10.0 * math.log10(max(float(ref_pow[mask].mean()), _EPS_POWER))
            gains[i] = max(-clip, min(clip, pw * (r_db - t_db)))
            has_bins[i] = True
    if not np.any(has_bins):
        return tst.copy()
    if not np.all(has_bins):
        idx = np.arange(n_bands)
        gains = np.interp(idx, idx[has_bins], gains[has_bins])
    gain_lin = _interpolate_band_gains_linear(freqs, edges, gains)
    return tst * gain_lin


def score_eq_matched_pair(
    test_audio: np.ndarray,
    ref_audio: np.ndarray,
    sample_rate: int,
    encoder: Callable[[np.ndarray, int], np.ndarray],
    *,
    ref_sample_rate: int | None = None,
    bands: int = DEFAULT_EQ_BANDS,
    power: float = DEFAULT_EQ_POWER,
    gain_clip_db: float = DEFAULT_GAIN_CLIP_DB,
    f_low: float = DEFAULT_F_LOW,
    top_share: float = DEFAULT_TOP_SHARE,
    nperseg: int = DEFAULT_NPERSEG,
) -> dict[str, float]:
    sr = _check_sample_rate(sample_rate, ref_sample_rate)
    matched = eq_match_audio(
        test_audio,
        ref_audio,
        sr,
        bands=bands,
        power=power,
        gain_clip_db=gain_clip_db,
        f_low=f_low,
        top_share=top_share,
        nperseg=nperseg,
    )
    ref_levels = band_levels_db(ref_audio, sr, bands=bands, f_low=f_low, top_share=top_share, nperseg=nperseg)
    before = float(
        np.max(
            np.abs(
                band_levels_db(test_audio, sr, bands=bands, f_low=f_low, top_share=top_share, nperseg=nperseg)
                - ref_levels
            )
        )
    )
    after = float(
        np.max(
            np.abs(
                band_levels_db(matched, sr, bands=bands, f_low=f_low, top_share=top_share, nperseg=nperseg) - ref_levels
            )
        )
    )
    ref_emb = encoder(ref_audio, sr)
    raw_cos = float(cosine_similarity(encoder(test_audio, sr), ref_emb))
    eq_cos = float(cosine_similarity(encoder(matched, sr), ref_emb))
    return {
        COL_RAW: round(raw_cos, 6),
        COL_EQ_MATCH: round(eq_cos, 6),
        "max_band_diff_before_db": round(before, 4),
        "max_band_diff_after_db": round(after, 4),
    }


def attach_eq_match_column(
    rows: Sequence[Mapping[str, Any]],
    eq_scores: Mapping[str, float],
    *,
    id_key: str = "id",
    col: str = COL_EQ_MATCH,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        rid = row.get(id_key)
        if rid in eq_scores and eq_scores[rid] is not None:
            item[col] = round(_finite_float(eq_scores[rid], f"eq_scores[{rid!r}]", lo=-1.0, hi=1.0), 6)
        else:
            item[col] = None
        out.append(item)
    return out


def _row_number(row: Mapping[str, Any], key: str) -> float | None:
    val = row.get(key)
    if val is None or isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def resolve_identity_score(
    row: Mapping[str, Any],
    *,
    mode: str = "raw",
) -> tuple[float | None, str | None, bool]:
    if mode not in _MODE_COLUMNS:
        raise ValueError(f"unknown mode {mode!r}; expected one of {sorted(_MODE_COLUMNS)}")
    for col in _MODE_COLUMNS[mode]:
        val = _row_number(row, col)
        if val is not None:
            return val, col, False
    if mode != "raw":
        for col in _FALLBACK_COLUMNS:
            val = _row_number(row, col)
            if val is not None:
                return val, col, True
    return None, None, False


def check_speaker_identity_gate(
    row: Mapping[str, Any],
    *,
    min_cos: float = DEFAULT_MIN_COS,
    mode: str = "raw",
) -> dict[str, Any]:
    floor = _finite_float(min_cos, "min_cos", lo=-1.0, hi=1.0)
    score, source, used_fallback = resolve_identity_score(row, mode=mode)
    return {
        "gate": "speaker_identity",
        "mode": mode,
        "min_cos": floor,
        "score": None if score is None else round(score, 6),
        "source_column": source,
        "used_fallback": used_fallback,
        "pass": score is not None and score >= floor,
    }


def summarize_identity_columns(
    rows: Sequence[Mapping[str, Any]],
    *,
    min_cos: float = DEFAULT_MIN_COS,
) -> dict[str, Any]:
    floor = _finite_float(min_cos, "min_cos", lo=-1.0, hi=1.0)
    columns: dict[str, dict[str, Any]] = {}
    for mode, name in (("raw", COL_RAW), ("mood_proj", COL_MOOD_PROJ), ("eq_match", COL_EQ_MATCH)):
        vals: list[float] = []
        deltas: list[float] = []
        for row in rows:
            score, _, used_fallback = resolve_identity_score(row, mode=mode)
            if score is None or used_fallback:
                continue
            vals.append(score)
            if mode != "raw":
                raw_score, _, _ = resolve_identity_score(row, mode="raw")
                if raw_score is not None:
                    deltas.append(score - raw_score)
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            columns[name] = {
                "n": int(len(vals)),
                "pass_count": int(np.sum(arr >= floor)),
                "pass_rate": round(float(np.mean(arr >= floor)), 4),
                "median": round(float(np.median(arr)), 4),
                "min": round(float(np.min(arr)), 4),
                "median_delta_vs_raw": round(float(np.median(deltas)), 4) if deltas else None,
            }
        else:
            columns[name] = {
                "n": 0,
                "pass_count": 0,
                "pass_rate": None,
                "median": None,
                "min": None,
                "median_delta_vs_raw": None,
            }
    return {"rows": len(rows), "min_cos": floor, "columns": columns}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line, parse_constant=_sio.reject_nonfinite) for line in _sio.read_text_safe(path, encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, allow_nan=False) for r in rows)
    _sio.write_text_atomic(path, text + ("\n" if text else ""), encoding="utf-8")


def _cmd_mood_proj(args: argparse.Namespace) -> int:
    rows = _read_jsonl(args.rows)
    emb_map = {r["id"]: _finite_array(r["emb"], f"ecapa[{r['id']!r}]", ndim=1) for r in _read_jsonl(args.ecapa)}
    bare_rows = _read_jsonl(args.bare)
    bare_entries = [
        {"voice": r["voice"], "emb": _finite_array(r["emb"], "bare.emb", ndim=1) if "emb" in r else emb_map[r["id"]]}
        for r in bare_rows
        if "emb" in r or r.get("id") in emb_map
    ]
    take_entries = [
        {"voice": r["voice"], "mood": r["mood"], "emb": emb_map[r["id"]]}
        for r in rows
        if r.get("id") in emb_map and r.get("voice") and r.get("mood")
    ]
    voices = sorted({r["voice"] for r in take_entries} & {r["voice"] for r in bare_entries})
    subspaces: dict[str, np.ndarray] = {}
    centroids: dict[str, np.ndarray] = {}
    for v in voices:
        u, c = fit_voice_mood_subspace(
            take_entries,
            bare_entries,
            voice=v,
            energy=args.energy,
            k_cap=args.k_cap,
        )
        subspaces[v] = u
        centroids[v] = c
    enriched = attach_mood_proj_column(rows, emb_map, bare_centroids=centroids, subspaces=subspaces)
    _write_jsonl(args.out, enriched)
    print(json.dumps(summarize_identity_columns(enriched, min_cos=args.min_cos), indent=1, allow_nan=False))
    return 0


def _cmd_eq_match_column(args: argparse.Namespace) -> int:
    rows = _read_jsonl(args.rows)
    scores: dict[str, float] = {}
    for r in _read_jsonl(args.scores):
        if "id" in r and COL_EQ_MATCH in r and r[COL_EQ_MATCH] is not None:
            scores[r["id"]] = r[COL_EQ_MATCH]
    enriched = attach_eq_match_column(rows, scores)
    _write_jsonl(args.out, enriched)
    print(json.dumps(summarize_identity_columns(enriched, min_cos=args.min_cos), indent=1, allow_nan=False))
    return 0


def _cmd_summary(args: argparse.Namespace) -> int:
    rows = _read_jsonl(args.rows)
    print(json.dumps(summarize_identity_columns(rows, min_cos=args.min_cos), indent=1, allow_nan=False))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="voicetune speaker-id", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_mp = sub.add_parser("mood-proj", help="attach spk_sim_mood_proj from stored embeddings")
    p_mp.add_argument("--rows", type=Path, required=True)
    p_mp.add_argument("--ecapa", type=Path, required=True)
    p_mp.add_argument("--bare", type=Path, required=True)
    p_mp.add_argument("--out", type=Path, required=True)
    p_mp.add_argument("--energy", type=float, default=DEFAULT_ENERGY)
    p_mp.add_argument("--k-cap", type=int, default=DEFAULT_K_CAP)
    p_mp.add_argument("--min-cos", type=float, default=DEFAULT_MIN_COS)

    p_eq = sub.add_parser("eq-match-column", help="attach spk_sim_eq_match column to render rows")
    p_eq.add_argument("--rows", type=Path, required=True)
    p_eq.add_argument("--scores", type=Path, required=True)
    p_eq.add_argument("--out", type=Path, required=True)
    p_eq.add_argument("--min-cos", type=float, default=DEFAULT_MIN_COS)

    p_sum = sub.add_parser("summary", help="summarize raw, mood-projected and EQ-matched identity columns")
    p_sum.add_argument("--rows", type=Path, required=True)
    p_sum.add_argument("--min-cos", type=float, default=DEFAULT_MIN_COS)

    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.cmd == "mood-proj":
        return _cmd_mood_proj(args)
    if args.cmd == "eq-match-column":
        return _cmd_eq_match_column(args)
    return _cmd_summary(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
