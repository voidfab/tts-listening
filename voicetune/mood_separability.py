"""Acoustic mood-table separability verifier and parity gate (pure stdlib).

Evaluates whether acoustic utterance summaries across moods are separable using a
leak-free leave-one-line-out nearest-centroid classifier and a standardized
multivariate Fisher discriminant ratio (``between_mood_var / within_mood_var``).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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

SCHEMA_VERSION = "mood_separability.v1"
FEATURE_NAMES: tuple[str, ...] = (
    "f0_median_st",
    "speaking_rate_wps",
    "rms_dbfs",
    "spectral_tilt_db",
    "pause_ratio",
)

DEFAULT_MIN_MACRO_F1 = 0.65
DEFAULT_MAX_F1_DROP = 0.05
DEFAULT_MIN_MOODS = 2
DEFAULT_MIN_LINES = 4
DEFAULT_MIN_ROWS_PER_MOOD = 2
FISHER_ZERO_WITHIN_EPS = 1e-6
FLOAT_EPS = 1e-12

SAD_MOOD_NAME = "sad"
NON_SAD_MOODS: tuple[str, ...] = ("empathetic", "calm_brief", "operator_dry", "sarcastic", "curious")
DEFAULT_MAX_SAD_COSINE = 0.25
DEFAULT_MAX_NON_SAD_P_SAD = 0.20


def _non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}: expected non-empty string, got {value!r}")
    return value.strip()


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


def _min_int(value: object, name: str, lo: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < lo:
        raise ValueError(f"{name}: expected int >= {lo}, got {value!r}")
    return value


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {token!r}")


@dataclass(frozen=True)
class MoodUtteranceFeatures:
    line_id: str
    mood: str
    f0_median_st: float
    speaking_rate_wps: float
    rms_dbfs: float
    spectral_tilt_db: float
    pause_ratio: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "line_id", _non_empty_str(self.line_id, "line_id"))
        object.__setattr__(self, "mood", _non_empty_str(self.mood, "mood"))
        object.__setattr__(self, "f0_median_st", _finite(self.f0_median_st, "f0_median_st"))
        object.__setattr__(self, "speaking_rate_wps", _finite(self.speaking_rate_wps, "speaking_rate_wps", lo=0.0))
        object.__setattr__(self, "rms_dbfs", _finite(self.rms_dbfs, "rms_dbfs"))
        object.__setattr__(self, "spectral_tilt_db", _finite(self.spectral_tilt_db, "spectral_tilt_db"))
        object.__setattr__(self, "pause_ratio", _finite(self.pause_ratio, "pause_ratio", lo=0.0, hi=1.0))

    def feature_vector(self) -> tuple[float, float, float, float, float]:
        return (
            self.f0_median_st,
            self.speaking_rate_wps,
            self.rms_dbfs,
            self.spectral_tilt_db,
            self.pause_ratio,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_id": self.line_id,
            "mood": self.mood,
            "f0_median_st": self.f0_median_st,
            "speaking_rate_wps": self.speaking_rate_wps,
            "rms_dbfs": self.rms_dbfs,
            "spectral_tilt_db": self.spectral_tilt_db,
            "pause_ratio": self.pause_ratio,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> MoodUtteranceFeatures:
        if not isinstance(raw, Mapping):
            raise ValueError(f"row must be a mapping, got {type(raw).__name__}")
        required = ("line_id", "mood", *FEATURE_NAMES)
        missing = [k for k in required if k not in raw]
        if missing:
            raise ValueError(f"missing required feature keys: {', '.join(missing)}")
        return cls(
            line_id=raw["line_id"],
            mood=raw["mood"],
            f0_median_st=raw["f0_median_st"],
            speaking_rate_wps=raw["speaking_rate_wps"],
            rms_dbfs=raw["rms_dbfs"],
            spectral_tilt_db=raw["spectral_tilt_db"],
            pause_ratio=raw["pause_ratio"],
        )


def _coerce_rows(
    rows: Sequence[MoodUtteranceFeatures | Mapping[str, Any]],
    *,
    label: str = "rows",
) -> list[MoodUtteranceFeatures]:
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise ValueError(f"{label}: expected a sequence of MoodUtteranceFeatures or mappings")
    validated: list[MoodUtteranceFeatures] = []
    seen_pairs: set[tuple[str, str]] = set()
    for idx, item in enumerate(rows):
        if isinstance(item, MoodUtteranceFeatures):
            try:
                _non_empty_str(item.line_id, "line_id")
                _non_empty_str(item.mood, "mood")
                _finite(item.f0_median_st, "f0_median_st")
                _finite(item.speaking_rate_wps, "speaking_rate_wps", lo=0.0)
                _finite(item.rms_dbfs, "rms_dbfs")
                _finite(item.spectral_tilt_db, "spectral_tilt_db")
                _finite(item.pause_ratio, "pause_ratio", lo=0.0, hi=1.0)
            except ValueError as exc:
                raise ValueError(f"{label}[{idx}]: {exc}") from exc
            feat = item
        elif isinstance(item, Mapping):
            try:
                feat = MoodUtteranceFeatures.from_mapping(item)
            except ValueError as exc:
                raise ValueError(f"{label}[{idx}]: {exc}") from exc
        else:
            raise ValueError(f"{label}[{idx}]: expected MoodUtteranceFeatures or mapping, got {type(item).__name__}")
        key = (feat.line_id, feat.mood)
        if key in seen_pairs:
            raise ValueError(f"{label}[{idx}]: duplicate (line_id, mood) pair {key!r}")
        seen_pairs.add(key)
        validated.append(feat)
    return validated


def load_mood_table(path: Path) -> list[MoodUtteranceFeatures]:
    text = _sio.read_text_safe(path, encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        raw_rows: list[Any] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped, parse_constant=_reject_json_constant)
            if not isinstance(item, Mapping):
                raise ValueError(f"{path}:{lineno}: expected JSON object row")
            raw_rows.append(item)
        return _coerce_rows(raw_rows, label=str(path))

    parsed = json.loads(text, parse_constant=_reject_json_constant)
    if isinstance(parsed, Mapping) and isinstance(parsed.get("rows"), list):
        return _coerce_rows(parsed["rows"], label=str(path))
    if isinstance(parsed, list):
        return _coerce_rows(parsed, label=str(path))
    raise ValueError(f"{path}: expected JSON list of rows or object with 'rows' list")


def _row_counts_by_mood(rows: Sequence[MoodUtteranceFeatures]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row.mood] = counts.get(row.mood, 0) + 1
    return dict(sorted(counts.items()))


def _standardize_fold(
    train_vectors: Sequence[tuple[float, ...]],
) -> tuple[list[float], list[float]]:
    dim = len(FEATURE_NAMES)
    n = len(train_vectors)
    means = [sum(vec[d] for vec in train_vectors) / n for d in range(dim)]
    stds: list[float] = []
    for d in range(dim):
        var = sum((vec[d] - means[d]) ** 2 for vec in train_vectors) / n
        stds.append(math.sqrt(var) if var > FLOAT_EPS else 0.0)
    return means, stds


def _zscore(vec: tuple[float, ...], means: Sequence[float], stds: Sequence[float]) -> tuple[float, ...]:
    return tuple(((vec[d] - means[d]) / stds[d]) if stds[d] > FLOAT_EPS else 0.0 for d in range(len(vec)))


def _compute_fisher_stats(
    rows: Sequence[MoodUtteranceFeatures],
    vectors: Sequence[tuple[float, ...]],
    moods: Sequence[str],
) -> tuple[float, float, float, dict[str, float]]:
    n = len(rows)
    dim = len(FEATURE_NAMES)
    mood_indices: dict[str, list[int]] = {m: [] for m in moods}
    for idx, row in enumerate(rows):
        mood_indices[row.mood].append(idx)

    between_sum = 0.0
    within_sum = 0.0
    per_feature_fisher: dict[str, float] = {}

    for d, feat_name in enumerate(FEATURE_NAMES):
        col = [vectors[i][d] for i in range(n)]
        overall_mean = sum(col) / n
        total_var = sum((v - overall_mean) ** 2 for v in col) / n
        if total_var <= FLOAT_EPS:
            per_feature_fisher[feat_name] = 0.0
            continue

        between_raw = 0.0
        within_raw = 0.0
        for m in moods:
            idxs = mood_indices[m]
            m_vals = [col[i] for i in idxs]
            m_mean = sum(m_vals) / len(m_vals)
            between_raw += len(m_vals) * ((m_mean - overall_mean) ** 2)
            within_raw += sum((v - m_mean) ** 2 for v in m_vals)
        between_raw /= n
        within_raw /= n

        between_std = between_raw / total_var
        within_std = within_raw / total_var
        between_sum += between_std
        within_sum += within_std
        feat_ratio = (between_std / max(within_std, FISHER_ZERO_WITHIN_EPS)) if between_std > 0.0 else 0.0
        per_feature_fisher[feat_name] = round(feat_ratio, 6)

    between_mood_var = between_sum / dim
    within_mood_var = within_sum / dim
    fisher_ratio = (between_mood_var / max(within_mood_var, FISHER_ZERO_WITHIN_EPS)) if between_mood_var > 0.0 else 0.0
    return between_mood_var, within_mood_var, fisher_ratio, per_feature_fisher


def _validate_vector(
    vec: object,
    name: str,
    *,
    expected_dim: int | None = None,
) -> tuple[float, ...]:
    if isinstance(vec, (str, bytes)) or not isinstance(vec, Sequence):
        raise ValueError(f"{name}: expected non-empty sequence of finite numbers, got {type(vec).__name__}")
    if not vec:
        raise ValueError(f"{name}: vector must not be empty")
    out = tuple(_finite(v, f"{name}[{idx}]") for idx, v in enumerate(vec))
    if expected_dim is not None and len(out) != expected_dim:
        raise ValueError(f"{name}: dimension mismatch ({len(out)} != {expected_dim})")
    return out


def validate_mood_vectors(vectors: Mapping[str, Sequence[float]]) -> dict[str, tuple[float, ...]]:
    if not isinstance(vectors, Mapping) or not vectors:
        raise ValueError("vectors: expected non-empty mapping of mood -> finite vector")
    cleaned: dict[str, tuple[float, ...]] = {}
    dim: int | None = None
    for raw_mood, raw_vec in vectors.items():
        mood = _non_empty_str(raw_mood, "mood").lower()
        if mood in cleaned:
            raise ValueError(f"vectors: duplicate mood key after normalization: {mood!r}")
        vec = _validate_vector(raw_vec, f"vectors[{mood!r}]", expected_dim=dim)
        dim = len(vec)
        cleaned[mood] = vec
    return cleaned


def orthogonal_projection_against_reference(
    vector: Sequence[float],
    reference: Sequence[float],
    *,
    name: str = "vector",
    reference_name: str = SAD_MOOD_NAME,
) -> dict[str, Any]:
    ref = _validate_vector(reference, reference_name)
    vec = _validate_vector(vector, name, expected_dim=len(ref))
    ref_norm = math.sqrt(sum(x * x for x in ref))
    if not math.isfinite(ref_norm) or ref_norm <= FLOAT_EPS:
        raise ValueError(f"{reference_name}: reference vector must have finite non-zero norm")
    vec_norm = math.sqrt(sum(x * x for x in vec))
    if not math.isfinite(vec_norm) or vec_norm <= FLOAT_EPS:
        raise ValueError(f"{name}: mood vector must have finite non-zero norm")

    unit_ref = tuple(x / ref_norm for x in ref)
    dot = sum(v * r for v, r in zip(vec, ref))
    cosine = max(-1.0, min(1.0, dot / (vec_norm * ref_norm)))
    proj_scalar = dot / ref_norm
    orth_vec = tuple(v - proj_scalar * u for v, u in zip(vec, unit_ref))
    orth_norm = math.sqrt(sum(x * x for x in orth_vec))
    orth_ratio = max(0.0, min(1.0, orth_norm / vec_norm))
    if not all(math.isfinite(x) for x in (cosine, proj_scalar, orth_norm, orth_ratio)):
        raise ValueError(f"{name}: non-finite orthogonal projection diagnostic")
    return {
        "cosine_to_sad": round(cosine, 6),
        "abs_cosine_to_sad": round(abs(cosine), 6),
        "projection_scalar": round(proj_scalar, 6),
        "vector_norm": round(vec_norm, 6),
        "parallel_norm": round(abs(proj_scalar), 6),
        "orthogonal_norm": round(orth_norm, 6),
        "orthogonal_ratio": round(orth_ratio, 6),
        "orthogonal_vector": [round(x, 6) for x in orth_vec],
    }


def audit_sad_crosstalk(
    vectors: Mapping[str, Sequence[float]],
    *,
    p_sad_by_mood: Mapping[str, float] | None = None,
    sad_mood: str = SAD_MOOD_NAME,
    non_sad_moods: Sequence[str] = NON_SAD_MOODS,
    max_sad_cosine: float = DEFAULT_MAX_SAD_COSINE,
    max_non_sad_p_sad: float = DEFAULT_MAX_NON_SAD_P_SAD,
    require_all_non_sad_moods: bool = False,
) -> dict[str, Any]:
    cos_cap = _finite(max_sad_cosine, "max_sad_cosine", lo=0.0, hi=1.0)
    p_sad_cap = _finite(max_non_sad_p_sad, "max_non_sad_p_sad", lo=0.0, hi=1.0)
    sad_key = _non_empty_str(sad_mood, "sad_mood").lower()
    tracked_non_sad = tuple(_non_empty_str(m, "non_sad_mood").lower() for m in non_sad_moods)

    clean_vectors = validate_mood_vectors(vectors)
    if sad_key not in clean_vectors:
        raise ValueError(f"vectors: missing required sad reference mood {sad_key!r}")
    sad_vec = clean_vectors[sad_key]
    sad_norm = math.sqrt(sum(x * x for x in sad_vec))
    if not math.isfinite(sad_norm) or sad_norm <= FLOAT_EPS:
        raise ValueError(f"vectors[{sad_key!r}]: sad reference vector must have finite non-zero norm")

    clean_p_sad: dict[str, float] = {}
    if p_sad_by_mood is not None:
        if not isinstance(p_sad_by_mood, Mapping):
            raise ValueError("p_sad_by_mood: expected mapping of mood -> p_sad in [0, 1]")
        for raw_m, raw_p in p_sad_by_mood.items():
            mk = _non_empty_str(raw_m, "p_sad_by_mood key").lower()
            clean_p_sad[mk] = _finite(raw_p, f"p_sad_by_mood[{mk!r}]", lo=0.0, hi=1.0)

    non_sad_keys = sorted(m for m in clean_vectors if m != sad_key)
    if not non_sad_keys:
        raise ValueError("vectors: at least one non-sad mood vector is required")

    failures: list[str] = []
    missing_non_sad = [m for m in tracked_non_sad if m not in clean_vectors]
    if require_all_non_sad_moods and missing_non_sad:
        failures.append(f"missing_non_sad_moods:{','.join(missing_non_sad)}")

    per_mood: dict[str, dict[str, Any]] = {}
    cosines: list[float] = []
    observed_p_sads: list[float] = []

    for m in non_sad_keys:
        diag = orthogonal_projection_against_reference(clean_vectors[m], sad_vec, name=m, reference_name=sad_key)
        cosines.append(diag["cosine_to_sad"])
        mood_failures: list[str] = []
        if diag["cosine_to_sad"] > cos_cap + FLOAT_EPS:
            flag = f"sad_projection_breach:{m}:{diag['cosine_to_sad']:.6f}>{cos_cap:.6f}"
            mood_failures.append(flag)
            failures.append(flag)
        p_sad_val = clean_p_sad.get(m)
        if p_sad_val is not None:
            observed_p_sads.append(p_sad_val)
            if p_sad_val >= p_sad_cap - FLOAT_EPS:
                flag = f"sad_crosstalk_p_sad_breach:{m}:{p_sad_val:.4f}>={p_sad_cap:.4f}"
                mood_failures.append(flag)
                failures.append(flag)
        per_mood[m] = {
            **diag,
            "p_sad": round(p_sad_val, 4) if p_sad_val is not None else None,
            "passed": len(mood_failures) == 0,
            "failures": mood_failures,
        }

    for m, p_sad_val in sorted(clean_p_sad.items()):
        if m == sad_key or m in per_mood:
            continue
        observed_p_sads.append(p_sad_val)
        if p_sad_val >= p_sad_cap - FLOAT_EPS:
            failures.append(f"sad_crosstalk_p_sad_breach:{m}:{p_sad_val:.4f}>={p_sad_cap:.4f}")

    passed = len(failures) == 0
    return {
        "schema_version": SCHEMA_VERSION,
        "gate": "sad_crosstalk_geometry",
        "passed": passed,
        "pass": passed,
        "sad_mood": sad_key,
        "tracked_non_sad_moods": list(tracked_non_sad),
        "missing_non_sad_moods": missing_non_sad,
        "thresholds": {
            "max_sad_cosine": cos_cap,
            "max_non_sad_p_sad": p_sad_cap,
            "require_all_non_sad_moods": require_all_non_sad_moods,
        },
        "max_observed_sad_cosine": round(max(cosines), 6),
        "max_observed_non_sad_p_sad": round(max(observed_p_sads), 4) if observed_p_sads else None,
        "failures": failures,
        "per_mood": per_mood,
    }


def compute_mood_separability(
    rows: Sequence[MoodUtteranceFeatures | Mapping[str, Any]],
) -> dict[str, Any]:
    validated = _coerce_rows(rows)
    if not validated:
        raise ValueError("rows must not be empty")

    mood_counts = _row_counts_by_mood(validated)
    moods = sorted(mood_counts.keys())
    if len(moods) < 2:
        raise ValueError(f"at least 2 distinct moods are required, got {len(moods)}")
    undersized = {m: c for m, c in mood_counts.items() if c < 2}
    if undersized:
        raise ValueError(f"each mood requires at least 2 rows for leave-one-out evaluation: {undersized}")

    vectors = [row.feature_vector() for row in validated]
    confusion: dict[str, dict[str, int]] = {actual: {pred: 0 for pred in moods} for actual in moods}

    # Hold out all rows sharing line_id (exact single-row LOO when line_ids are unique,
    # and leak-free leave-one-line-out when a line is rendered across multiple moods).
    line_to_indices: dict[str, list[int]] = {}
    for idx, row in enumerate(validated):
        line_to_indices.setdefault(row.line_id, []).append(idx)

    for held_line in sorted(line_to_indices.keys()):
        held_indices = set(line_to_indices[held_line])
        train_indices = [idx for idx in range(len(validated)) if idx not in held_indices]
        train_vectors = [vectors[idx] for idx in train_indices]
        means, stds = _standardize_fold(train_vectors)

        centroids_sum: dict[str, list[float]] = {m: [0.0] * len(FEATURE_NAMES) for m in moods}
        centroids_cnt: dict[str, int] = {m: 0 for m in moods}
        for idx in train_indices:
            mood = validated[idx].mood
            zvec = _zscore(vectors[idx], means, stds)
            acc = centroids_sum[mood]
            for d, val in enumerate(zvec):
                acc[d] += val
            centroids_cnt[mood] += 1

        centroids: dict[str, tuple[float, ...]] = {}
        for m in moods:
            cnt = centroids_cnt[m]
            if cnt <= 0:
                raise ValueError(f"mood {m!r} has no training rows when holding out line_id={held_line!r}")
            centroids[m] = tuple(v / cnt for v in centroids_sum[m])

        for idx in line_to_indices[held_line]:
            ztest = _zscore(vectors[idx], means, stds)
            best_mood = moods[0]
            best_dist = math.inf
            for m in moods:
                c = centroids[m]
                dist = sum((ztest[d] - c[d]) ** 2 for d in range(len(FEATURE_NAMES)))
                if dist < best_dist - FLOAT_EPS:
                    best_dist = dist
                    best_mood = m
            confusion[validated[idx].mood][best_mood] += 1

    per_mood: dict[str, dict[str, Any]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    total_correct = 0

    for m in moods:
        tp = confusion[m][m]
        support = sum(confusion[m].values())
        predicted_count = sum(confusion[actual][m] for actual in moods)
        precision = (tp / predicted_count) if predicted_count > 0 else 0.0
        recall = (tp / support) if support > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
        per_mood[m] = {
            "support": support,
            "predicted_count": predicted_count,
            "tp": tp,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        total_correct += tp

    macro_precision = sum(precisions) / len(moods)
    macro_recall = sum(recalls) / len(moods)
    macro_f1 = sum(f1s) / len(moods)
    accuracy = total_correct / len(validated)
    chance_accuracy = 1.0 / len(moods)

    between_var, within_var, fisher_ratio, per_feature_fisher = _compute_fisher_stats(validated, vectors, moods)
    fisher_norm = (fisher_ratio / (1.0 + fisher_ratio)) if fisher_ratio > 0.0 else 0.0
    separability_score = max(0.0, min(1.0, 0.5 * macro_f1 + 0.5 * fisher_norm))

    out: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "row_count": len(validated),
        "mood_count": len(moods),
        "line_count": len(line_to_indices),
        "moods": moods,
        "accuracy": round(accuracy, 6),
        "chance_accuracy": round(chance_accuracy, 6),
        "macro_precision": round(macro_precision, 6),
        "macro_recall": round(macro_recall, 6),
        "macro_f1": round(macro_f1, 6),
        "between_mood_var": round(between_var, 6),
        "within_mood_var": round(within_var, 6),
        "fisher_ratio": round(fisher_ratio, 6),
        "per_feature_fisher": per_feature_fisher,
        "separability_score": round(separability_score, 6),
        "per_mood": per_mood,
        "confusion_matrix": confusion,
    }

    if any(m.lower() == SAD_MOOD_NAME for m in moods):
        all_means, all_stds = _standardize_fold(vectors)
        c_sum: dict[str, list[float]] = {m.lower(): [0.0] * len(FEATURE_NAMES) for m in moods}
        c_cnt: dict[str, int] = {m.lower(): 0 for m in moods}
        for row, vec in zip(validated, vectors):
            mk = row.mood.lower()
            zv = _zscore(vec, all_means, all_stds)
            acc = c_sum[mk]
            for d, val in enumerate(zv):
                acc[d] += val
            c_cnt[mk] += 1
        std_centroids = {mk: tuple(v / c_cnt[mk] for v in c_sum[mk]) for mk in c_sum if c_cnt[mk] > 0}
        try:
            out["sad_crosstalk"] = audit_sad_crosstalk(std_centroids)
        except ValueError as exc:
            out["sad_crosstalk"] = {"passed": False, "pass": False, "error": str(exc)}
    return out


def _check_table_coverage(
    rows: Sequence[MoodUtteranceFeatures],
    *,
    prefix: str,
    min_moods: int,
    min_lines: int,
    min_rows_per_mood: int,
) -> tuple[list[str], bool]:
    failures: list[str] = []
    mood_counts = _row_counts_by_mood(rows)
    line_count = len({r.line_id for r in rows})
    if len(mood_counts) < min_moods:
        failures.append(f"{prefix}_insufficient_moods:{len(mood_counts)}<{min_moods}")
    if line_count < min_lines:
        failures.append(f"{prefix}_insufficient_lines:{line_count}<{min_lines}")
    low_moods = [m for m, c in mood_counts.items() if c < min_rows_per_mood]
    if low_moods:
        failures.append(f"{prefix}_insufficient_rows_per_mood:{','.join(low_moods)}<{min_rows_per_mood}")
    scorable = len(mood_counts) >= 2 and all(c >= 2 for c in mood_counts.values())
    return failures, scorable


def compare_mood_tables(
    baseline_rows: Sequence[MoodUtteranceFeatures | Mapping[str, Any]],
    live_rows: Sequence[MoodUtteranceFeatures | Mapping[str, Any]],
    min_macro_f1: float = DEFAULT_MIN_MACRO_F1,
    max_f1_drop: float = DEFAULT_MAX_F1_DROP,
    *,
    min_moods: int = DEFAULT_MIN_MOODS,
    min_lines: int = DEFAULT_MIN_LINES,
    min_rows_per_mood: int = DEFAULT_MIN_ROWS_PER_MOOD,
    require_baseline_mood_coverage: bool = True,
) -> dict[str, Any]:
    floor_f1 = _finite(min_macro_f1, "min_macro_f1", lo=0.0, hi=1.0)
    max_drop = _finite(max_f1_drop, "max_f1_drop", lo=0.0, hi=1.0)
    req_moods = _min_int(min_moods, "min_moods", 2)
    req_lines = _min_int(min_lines, "min_lines", 2)
    req_rows_per_mood = _min_int(min_rows_per_mood, "min_rows_per_mood", 2)

    base_validated = _coerce_rows(baseline_rows, label="baseline_rows")
    live_validated = _coerce_rows(live_rows, label="live_rows")

    failures: list[str] = []
    base_cov_failures, base_scorable = _check_table_coverage(
        base_validated,
        prefix="baseline",
        min_moods=req_moods,
        min_lines=req_lines,
        min_rows_per_mood=req_rows_per_mood,
    )
    live_cov_failures, live_scorable = _check_table_coverage(
        live_validated,
        prefix="live",
        min_moods=req_moods,
        min_lines=req_lines,
        min_rows_per_mood=req_rows_per_mood,
    )
    failures.extend(base_cov_failures)
    failures.extend(live_cov_failures)

    base_moods = {r.mood for r in base_validated}
    live_moods = {r.mood for r in live_validated}
    missing_baseline_moods = sorted(base_moods - live_moods)
    if require_baseline_mood_coverage and missing_baseline_moods:
        failures.append(f"missing_baseline_moods:{','.join(missing_baseline_moods)}")

    baseline_report = compute_mood_separability(base_validated) if base_scorable else None
    live_report = compute_mood_separability(live_validated) if live_scorable else None

    macro_f1_delta: float | None = None
    macro_f1_drop: float | None = None
    fisher_ratio_delta: float | None = None
    separability_score_delta: float | None = None
    per_mood_f1_delta: dict[str, float] = {}

    if live_report is not None and live_report["macro_f1"] + FLOAT_EPS < floor_f1:
        failures.append(f"live_below_min_macro_f1:{live_report['macro_f1']:.6f}<{floor_f1:.6f}")

    if baseline_report is not None and live_report is not None:
        base_f1 = baseline_report["macro_f1"]
        live_f1 = live_report["macro_f1"]
        raw_delta = live_f1 - base_f1
        raw_drop = base_f1 - live_f1
        macro_f1_delta = round(raw_delta, 6)
        macro_f1_drop = round(raw_drop, 6)
        fisher_ratio_delta = round(live_report["fisher_ratio"] - baseline_report["fisher_ratio"], 6)
        separability_score_delta = round(
            live_report["separability_score"] - baseline_report["separability_score"],
            6,
        )
        shared_moods = sorted(base_moods & live_moods)
        per_mood_f1_delta = {
            m: round(live_report["per_mood"][m]["f1"] - baseline_report["per_mood"][m]["f1"], 6) for m in shared_moods
        }
        if raw_drop > max_drop + FLOAT_EPS:
            failures.append(f"macro_f1_regression:{raw_drop:.6f}>{max_drop:.6f}")

    passed = len(failures) == 0
    return {
        "schema_version": SCHEMA_VERSION,
        "gate": "mood_separability_parity",
        "passed": passed,
        "pass": passed,
        "failures": failures,
        "missing_baseline_moods": missing_baseline_moods,
        "thresholds": {
            "min_macro_f1": floor_f1,
            "max_f1_drop": max_drop,
            "min_moods": req_moods,
            "min_lines": req_lines,
            "min_rows_per_mood": req_rows_per_mood,
            "require_baseline_mood_coverage": require_baseline_mood_coverage,
        },
        "macro_f1_delta": macro_f1_delta,
        "macro_f1_drop": macro_f1_drop,
        "fisher_ratio_delta": fisher_ratio_delta,
        "separability_score_delta": separability_score_delta,
        "per_mood_f1_delta": per_mood_f1_delta,
        "baseline": baseline_report,
        "live": live_report,
    }


def _synthetic_mood_table(
    *,
    centers: Mapping[str, tuple[float, float, float, float, float]],
    noise_scales: tuple[float, float, float, float, float],
    lines_per_mood: int,
    seed: int,
) -> list[MoodUtteranceFeatures]:
    rng = random.Random(seed)
    rows: list[MoodUtteranceFeatures] = []
    for line_idx in range(lines_per_mood):
        line_id = f"line_{line_idx:02d}"
        for mood in sorted(centers.keys()):
            c = centers[mood]
            f0 = c[0] + rng.gauss(0.0, noise_scales[0])
            rate = max(0.2, c[1] + rng.gauss(0.0, noise_scales[1]))
            rms = c[2] + rng.gauss(0.0, noise_scales[2])
            tilt = c[3] + rng.gauss(0.0, noise_scales[3])
            pause = max(0.0, min(0.95, c[4] + rng.gauss(0.0, noise_scales[4])))
            rows.append(
                MoodUtteranceFeatures(
                    line_id=line_id,
                    mood=mood,
                    f0_median_st=round(f0, 4),
                    speaking_rate_wps=round(rate, 4),
                    rms_dbfs=round(rms, 4),
                    spectral_tilt_db=round(tilt, 4),
                    pause_ratio=round(pause, 4),
                )
            )
    return rows


def _run_self_test() -> dict[str, Any]:
    separated_centers = {
        "calm": (-2.5, 2.3, -21.0, -9.5, 0.28),
        "bright": (3.2, 3.6, -15.5, -4.0, 0.10),
        "serious": (-1.8, 2.7, -18.5, -7.0, 0.20),
        "playful": (2.6, 3.3, -16.0, -5.0, 0.14),
    }
    collapsed_center = (0.0, 2.9, -18.0, -6.5, 0.18)
    collapsed_centers = {m: collapsed_center for m in separated_centers}
    regressed_centers = {
        "calm": (-2.5, 2.3, -21.0, -9.5, 0.28),
        "bright": (0.2, 2.9, -18.0, -6.4, 0.18),
        "serious": (0.0, 2.8, -18.1, -6.6, 0.19),
        "playful": (0.1, 2.9, -18.0, -6.5, 0.18),
    }

    baseline = _synthetic_mood_table(
        centers=separated_centers,
        noise_scales=(0.25, 0.08, 0.35, 0.25, 0.015),
        lines_per_mood=10,
        seed=17,
    )
    live_good = _synthetic_mood_table(
        centers=separated_centers,
        noise_scales=(0.28, 0.09, 0.40, 0.28, 0.016),
        lines_per_mood=10,
        seed=23,
    )
    collapsed = _synthetic_mood_table(
        centers=collapsed_centers,
        noise_scales=(0.60, 0.25, 0.90, 0.60, 0.04),
        lines_per_mood=10,
        seed=29,
    )
    regressed = _synthetic_mood_table(
        centers=regressed_centers,
        noise_scales=(0.55, 0.22, 0.80, 0.55, 0.035),
        lines_per_mood=10,
        seed=41,
    )

    good_cmp = compare_mood_tables(baseline, live_good)
    collapsed_score = compute_mood_separability(collapsed)
    collapsed_cmp = compare_mood_tables(baseline, collapsed)
    regressed_cmp = compare_mood_tables(baseline, regressed)
    orth_crosstalk = audit_sad_crosstalk(
        {
            "sad": (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            "empathetic": (0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
            "calm_brief": (0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
            "operator_dry": (0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
            "sarcastic": (0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
            "curious": (0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        },
        p_sad_by_mood={m: 0.05 for m in NON_SAD_MOODS},
        require_all_non_sad_moods=True,
    )
    breach_crosstalk = audit_sad_crosstalk(
        {"sad": (1.0, 0.0), "empathetic": (0.9, 0.43)},
        p_sad_by_mood={"empathetic": 0.35},
    )

    checks = {
        "separated_passes": bool(
            good_cmp["passed"] and good_cmp["live"]["macro_f1"] >= 0.90 and good_cmp["live"]["fisher_ratio"] > 2.0
        ),
        "collapsed_fails": bool(
            not collapsed_cmp["passed"]
            and collapsed_score["macro_f1"] < DEFAULT_MIN_MACRO_F1
            and collapsed_score["fisher_ratio"] < 1.0
        ),
        "regression_fails": bool(
            not regressed_cmp["passed"]
            and regressed_cmp["macro_f1_drop"] is not None
            and regressed_cmp["macro_f1_drop"] > DEFAULT_MAX_F1_DROP
        ),
        "sad_crosstalk_orthogonal_passes": bool(orth_crosstalk["passed"]),
        "sad_crosstalk_breach_fails": bool(not breach_crosstalk["passed"]),
    }
    passed = all(checks.values())
    return {
        "schema_version": SCHEMA_VERSION,
        "self_test": True,
        "passed": passed,
        "pass": passed,
        "checks": checks,
        "separated_live_macro_f1": good_cmp["live"]["macro_f1"],
        "separated_live_fisher_ratio": good_cmp["live"]["fisher_ratio"],
        "collapsed_macro_f1": collapsed_score["macro_f1"],
        "collapsed_fisher_ratio": collapsed_score["fisher_ratio"],
        "regressed_macro_f1_drop": regressed_cmp["macro_f1_drop"],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voicetune.mood_separability",
        description="Pure-stdlib acoustic mood-table separability verifier and parity gate.",
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in deterministic self-test.")
    sub = parser.add_subparsers(dest="command")

    p_score = sub.add_parser("score", help="Score acoustic separability of a single mood table (.json/.jsonl).")
    p_score.add_argument("rows", type=Path, help="Path to mood feature rows (.json or .jsonl).")
    p_score.add_argument(
        "--min-macro-f1",
        type=float,
        default=DEFAULT_MIN_MACRO_F1,
        help="Minimum macro-F1 floor required for exit 0.",
    )
    p_score.add_argument("--out", type=Path, default=None, help="Optional JSON output file path.")

    p_cmp = sub.add_parser("compare", help="Compare live mood table against baseline under parity gate.")
    p_cmp.add_argument("baseline", type=Path, help="Path to baseline mood feature rows (.json or .jsonl).")
    p_cmp.add_argument("live", type=Path, help="Path to live mood feature rows (.json or .jsonl).")
    p_cmp.add_argument("--min-macro-f1", type=float, default=DEFAULT_MIN_MACRO_F1, help="Minimum live macro-F1 floor.")
    p_cmp.add_argument("--max-f1-drop", type=float, default=DEFAULT_MAX_F1_DROP, help="Maximum allowed macro-F1 drop.")
    p_cmp.add_argument("--min-moods", type=int, default=DEFAULT_MIN_MOODS, help="Minimum required distinct moods.")
    p_cmp.add_argument("--min-lines", type=int, default=DEFAULT_MIN_LINES, help="Minimum required distinct lines.")
    p_cmp.add_argument(
        "--min-rows-per-mood",
        type=int,
        default=DEFAULT_MIN_ROWS_PER_MOOD,
        help="Minimum required rows per mood.",
    )
    p_cmp.add_argument("--out", type=Path, default=None, help="Optional JSON output file path.")
    return parser


def _emit(payload: Mapping[str, Any], out: Path | None) -> None:
    rendered = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        _sio.write_text_atomic(out, rendered + "\n", encoding="utf-8")
    print(rendered)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_test:
        payload = _run_self_test()
        _emit(payload, None)
        return 0 if payload["passed"] else 1

    if args.command == "score":
        try:
            floor = _finite(args.min_macro_f1, "min_macro_f1", lo=0.0, hi=1.0)
            rows = load_mood_table(args.rows)
            payload = compute_mood_separability(rows)
            passed = payload["macro_f1"] + FLOAT_EPS >= floor
            payload["min_macro_f1"] = floor
            payload["passed"] = passed
            payload["pass"] = passed
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            payload = {
                "schema_version": SCHEMA_VERSION,
                "passed": False,
                "pass": False,
                "error": str(exc),
            }
        _emit(payload, args.out)
        return 0 if payload.get("passed") else 1

    if args.command == "compare":
        try:
            baseline_rows = load_mood_table(args.baseline)
            live_rows = load_mood_table(args.live)
            payload = compare_mood_tables(
                baseline_rows,
                live_rows,
                min_macro_f1=args.min_macro_f1,
                max_f1_drop=args.max_f1_drop,
                min_moods=args.min_moods,
                min_lines=args.min_lines,
                min_rows_per_mood=args.min_rows_per_mood,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            payload = {
                "schema_version": SCHEMA_VERSION,
                "gate": "mood_separability_parity",
                "passed": False,
                "pass": False,
                "error": str(exc),
            }
        _emit(payload, args.out)
        return 0 if payload.get("passed") else 1

    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
