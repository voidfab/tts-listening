from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest

from voicetune.mood_separability import (
    DEFAULT_MAX_NON_SAD_P_SAD,
    DEFAULT_MAX_SAD_COSINE,
    NON_SAD_MOODS,
    MoodUtteranceFeatures,
    audit_sad_crosstalk,
    compare_mood_tables,
    compute_mood_separability,
    main,
    orthogonal_projection_against_reference,
)

MOODS = ("calm", "bright", "serious", "playful")

SEPARATED_CENTERS: dict[str, tuple[float, float, float, float, float]] = {
    "calm": (-2.6, 2.2, -21.5, -9.8, 0.30),
    "bright": (3.4, 3.7, -15.0, -3.8, 0.09),
    "serious": (-1.7, 2.7, -18.5, -7.2, 0.21),
    "playful": (2.5, 3.3, -16.2, -5.1, 0.14),
}


def _make_table(
    centers: dict[str, tuple[float, float, float, float, float]],
    noise: tuple[float, float, float, float, float],
    *,
    lines_per_mood: int = 10,
    seed: int = 101,
) -> list[MoodUtteranceFeatures]:
    rng = random.Random(seed)
    rows: list[MoodUtteranceFeatures] = []
    for line_idx in range(lines_per_mood):
        line_id = f"utt_{line_idx:02d}"
        for mood in sorted(centers.keys()):
            c = centers[mood]
            rows.append(
                MoodUtteranceFeatures(
                    line_id=line_id,
                    mood=mood,
                    f0_median_st=round(c[0] + rng.gauss(0.0, noise[0]), 4),
                    speaking_rate_wps=round(max(0.2, c[1] + rng.gauss(0.0, noise[1])), 4),
                    rms_dbfs=round(c[2] + rng.gauss(0.0, noise[2]), 4),
                    spectral_tilt_db=round(c[3] + rng.gauss(0.0, noise[3]), 4),
                    pause_ratio=round(max(0.0, min(0.95, c[4] + rng.gauss(0.0, noise[4]))), 4),
                )
            )
    return rows


def test_well_separated_four_mood_table_passes_gate() -> None:
    baseline = _make_table(SEPARATED_CENTERS, (0.22, 0.08, 0.30, 0.22, 0.012), lines_per_mood=10, seed=11)
    live = _make_table(SEPARATED_CENTERS, (0.25, 0.09, 0.35, 0.25, 0.015), lines_per_mood=10, seed=19)
    assert len(baseline) == 40
    assert len(live) == 40

    scored = compute_mood_separability(live)
    assert scored["row_count"] == 40
    assert scored["mood_count"] == 4
    assert scored["line_count"] == 10
    assert scored["macro_f1"] >= 0.90
    assert scored["fisher_ratio"] > 2.0
    assert scored["separability_score"] >= 0.80
    assert scored["between_mood_var"] > scored["within_mood_var"]
    assert set(scored["per_mood"].keys()) == set(MOODS)
    assert sum(sum(row.values()) for row in scored["confusion_matrix"].values()) == 40
    json.dumps(scored, allow_nan=False)

    compared = compare_mood_tables(baseline, live)
    assert compared["passed"] is True
    assert compared["pass"] is True
    assert compared["failures"] == []
    assert compared["macro_f1_drop"] is not None
    assert compared["macro_f1_drop"] <= 0.05


def test_collapsed_indistinguishable_moods_fail_gate() -> None:
    shared = (0.0, 2.9, -18.0, -6.5, 0.18)
    collapsed_centers = {m: shared for m in MOODS}
    baseline = _make_table(SEPARATED_CENTERS, (0.22, 0.08, 0.30, 0.22, 0.012), lines_per_mood=10, seed=11)
    collapsed = _make_table(collapsed_centers, (0.65, 0.25, 0.95, 0.65, 0.04), lines_per_mood=10, seed=37)

    scored = compute_mood_separability(collapsed)
    assert scored["macro_f1"] < 0.65
    assert scored["fisher_ratio"] < 1.0
    assert scored["separability_score"] < 0.50

    compared = compare_mood_tables(baseline, collapsed)
    assert compared["passed"] is False
    assert any(f.startswith("live_below_min_macro_f1:") for f in compared["failures"])
    assert any(f.startswith("macro_f1_regression:") for f in compared["failures"])


def test_regression_in_live_table_fails_closed_with_exact_delta() -> None:
    baseline = _make_table(SEPARATED_CENTERS, (0.20, 0.07, 0.28, 0.20, 0.010), lines_per_mood=10, seed=5)
    # Collapse playful onto bright while keeping calm and serious distinct so live stays near/above 0.65
    # or slightly below, still producing a clear, exact macro_f1 drop beyond max_f1_drop=0.05.
    regressed_centers = dict(SEPARATED_CENTERS)
    regressed_centers["playful"] = regressed_centers["bright"]
    live = _make_table(regressed_centers, (0.30, 0.10, 0.40, 0.30, 0.018), lines_per_mood=10, seed=43)

    base_score = compute_mood_separability(baseline)
    live_score = compute_mood_separability(live)
    expected_drop = round(base_score["macro_f1"] - live_score["macro_f1"], 6)
    expected_delta = round(live_score["macro_f1"] - base_score["macro_f1"], 6)
    assert expected_drop > 0.05

    compared = compare_mood_tables(baseline, live, min_macro_f1=0.65, max_f1_drop=0.05)
    assert compared["passed"] is False
    assert compared["macro_f1_drop"] == pytest.approx(expected_drop, abs=1e-6)
    assert compared["macro_f1_delta"] == pytest.approx(expected_delta, abs=1e-6)
    assert any(f.startswith("macro_f1_regression:") for f in compared["failures"])


def test_insufficient_coverage_and_missing_moods_fail_closed() -> None:
    baseline = _make_table(SEPARATED_CENTERS, (0.20, 0.07, 0.28, 0.20, 0.010), lines_per_mood=6, seed=7)
    live_missing_mood = [r for r in baseline if r.mood != "playful"]
    cmp_missing = compare_mood_tables(baseline, live_missing_mood)
    assert cmp_missing["passed"] is False
    assert cmp_missing["missing_baseline_moods"] == ["playful"]
    assert any(f.startswith("missing_baseline_moods:") for f in cmp_missing["failures"])

    live_too_few_lines = [r for r in baseline if r.line_id in {"utt_00", "utt_01"}]
    cmp_few = compare_mood_tables(baseline, live_too_few_lines, min_lines=4)
    assert cmp_few["passed"] is False
    assert any(f.startswith("live_insufficient_lines:") for f in cmp_few["failures"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"f0_median_st": math.nan},
        {"f0_median_st": math.inf},
        {"speaking_rate_wps": -0.1},
        {"rms_dbfs": -math.inf},
        {"spectral_tilt_db": True},
        {"pause_ratio": 1.2},
        {"pause_ratio": -0.05},
        {"line_id": "   "},
        {"mood": ""},
    ],
)
def test_invalid_feature_inputs_raise_value_error(kwargs: dict[str, object]) -> None:
    valid: dict[str, object] = {
        "line_id": "utt_00",
        "mood": "calm",
        "f0_median_st": -1.5,
        "speaking_rate_wps": 2.5,
        "rms_dbfs": -19.0,
        "spectral_tilt_db": -8.0,
        "pause_ratio": 0.2,
    }
    valid.update(kwargs)
    with pytest.raises(ValueError):
        MoodUtteranceFeatures(**valid)  # type: ignore[arg-type]


def test_duplicate_pair_and_cli_exit_codes_and_self_test(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    baseline = _make_table(SEPARATED_CENTERS, (0.20, 0.07, 0.28, 0.20, 0.010), lines_per_mood=10, seed=13)
    live_good = _make_table(SEPARATED_CENTERS, (0.22, 0.08, 0.30, 0.22, 0.012), lines_per_mood=10, seed=17)
    collapsed = _make_table(
        {m: (0.0, 2.9, -18.0, -6.5, 0.18) for m in MOODS},
        (0.65, 0.25, 0.95, 0.65, 0.04),
        lines_per_mood=10,
        seed=31,
    )

    with pytest.raises(ValueError, match="duplicate"):
        compute_mood_separability([baseline[0], baseline[0], *baseline[1:]])

    base_path = tmp_path / "baseline.json"
    good_path = tmp_path / "live_good.jsonl"
    bad_path = tmp_path / "collapsed.json"
    nan_path = tmp_path / "nan_rows.json"

    base_path.write_text(json.dumps([r.to_dict() for r in baseline]), encoding="utf-8")
    good_path.write_text("\n".join(json.dumps(r.to_dict()) for r in live_good) + "\n", encoding="utf-8")
    bad_path.write_text(json.dumps({"rows": [r.to_dict() for r in collapsed]}), encoding="utf-8")
    nan_path.write_text('[{"line_id":"l0","mood":"calm","f0_median_st":NaN}]', encoding="utf-8")

    assert main(["score", str(good_path)]) == 0
    score_out = json.loads(capsys.readouterr().out)
    assert score_out["passed"] is True
    assert score_out["macro_f1"] >= 0.90

    assert main(["score", str(bad_path)]) == 1
    bad_out = json.loads(capsys.readouterr().out)
    assert bad_out["passed"] is False

    assert main(["score", str(nan_path)]) == 1
    nan_out = json.loads(capsys.readouterr().out)
    assert nan_out["passed"] is False
    assert "error" in nan_out

    assert main(["compare", str(base_path), str(good_path)]) == 0
    cmp_good = json.loads(capsys.readouterr().out)
    assert cmp_good["passed"] is True

    assert main(["compare", str(base_path), str(bad_path)]) == 1
    cmp_bad = json.loads(capsys.readouterr().out)
    assert cmp_bad["passed"] is False

    proc = subprocess.run(
        [sys.executable, "-m", "voicetune.mood_separability", "--self-test"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    st_payload = json.loads(proc.stdout)
    assert st_payload["passed"] is True
    assert all(st_payload["checks"].values())


def test_sad_crosstalk_orthogonal_moods_pass() -> None:
    assert set(NON_SAD_MOODS) == {"empathetic", "calm_brief", "operator_dry", "sarcastic", "curious"}
    vectors: dict[str, tuple[float, ...]] = {
        "sad": (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "empathetic": (0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
        "calm_brief": (0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        "operator_dry": (0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        "sarcastic": (0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        "curious": (-0.25, 0.0, 0.0, 0.0, 0.0, 1.0),
    }
    p_sad_by_mood = {m: 0.06 for m in NON_SAD_MOODS}

    rep = audit_sad_crosstalk(
        vectors,
        p_sad_by_mood=p_sad_by_mood,
        max_sad_cosine=DEFAULT_MAX_SAD_COSINE,
        max_non_sad_p_sad=DEFAULT_MAX_NON_SAD_P_SAD,
        require_all_non_sad_moods=True,
    )
    assert rep["passed"] is True
    assert rep["failures"] == []
    assert rep["max_observed_sad_cosine"] <= 0.0
    assert rep["max_observed_non_sad_p_sad"] == pytest.approx(0.06, abs=1e-6)
    for m in ("empathetic", "calm_brief", "operator_dry", "sarcastic"):
        assert rep["per_mood"][m]["cosine_to_sad"] == pytest.approx(0.0, abs=1e-6)
        assert rep["per_mood"][m]["orthogonal_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert rep["per_mood"]["curious"]["cosine_to_sad"] < 0.0
    json.dumps(rep, allow_nan=False)


def test_sad_crosstalk_breach_detected_on_projection_and_p_sad() -> None:
    vectors: dict[str, tuple[float, ...]] = {
        "sad": (1.0, 0.0, 0.0),
        "empathetic": (0.85, 0.52, 0.0),
        "calm_brief": (0.05, 0.99, 0.0),
        "operator_dry": (0.0, 0.0, 1.0),
    }
    p_sad_by_mood = {
        "empathetic": 0.12,
        "calm_brief": 0.24,
        "operator_dry": 0.05,
    }
    rep = audit_sad_crosstalk(
        vectors,
        p_sad_by_mood=p_sad_by_mood,
        max_sad_cosine=0.25,
        max_non_sad_p_sad=0.20,
    )
    assert rep["passed"] is False
    assert any(f.startswith("sad_projection_breach:empathetic:") for f in rep["failures"])
    assert any(f.startswith("sad_crosstalk_p_sad_breach:calm_brief:") for f in rep["failures"])
    assert rep["per_mood"]["empathetic"]["orthogonal_ratio"] < 0.60


@pytest.mark.parametrize(
    "bad_vectors,bad_p_sad",
    [
        ({"sad": (1.0, 0.0), "empathetic": (math.nan, 1.0)}, None),
        ({"sad": (1.0, 0.0), "calm_brief": (math.inf, 0.0)}, None),
        ({"sad": (-math.inf, 0.0), "operator_dry": (0.0, 1.0)}, None),
        ({"sad": (0.0, 0.0), "sarcastic": (0.0, 1.0)}, None),
        ({"sad": (1.0, 0.0), "curious": (0.0, 1.0, 0.0)}, None),
        ({"sad": (1.0, 0.0), "empathetic": (0.0, 1.0)}, {"empathetic": math.nan}),
        ({"sad": (1.0, 0.0), "empathetic": (0.0, 1.0)}, {"empathetic": math.inf}),
    ],
)
def test_sad_crosstalk_refuses_non_finite_and_degenerate_vectors(
    bad_vectors: dict[str, tuple[float, ...]],
    bad_p_sad: dict[str, float] | None,
) -> None:
    with pytest.raises(ValueError):
        audit_sad_crosstalk(bad_vectors, p_sad_by_mood=bad_p_sad)


def test_orthogonal_projection_rejects_non_finite_values() -> None:
    with pytest.raises(ValueError):
        orthogonal_projection_against_reference((math.nan, 1.0), (1.0, 0.0))
    with pytest.raises(ValueError):
        orthogonal_projection_against_reference((0.0, 1.0), (math.inf, 0.0))
