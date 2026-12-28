"""Tests for mood-projected and EQ-matched speaker identity (numpy only)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from voicetune import speaker_identity as SI  # noqa: E402

FS = 16000


def _tilt_audio(x: np.ndarray, fs: int, db_per_oct: float, pivot_hz: float = 1000.0) -> np.ndarray:
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    safe_f = np.maximum(freqs, 20.0)
    gain_db = db_per_oct * np.log2(safe_f / pivot_hz)
    gain_lin = np.where(freqs <= 0.0, 1.0, np.power(10.0, gain_db / 20.0))
    return np.fft.irfft(np.fft.rfft(x) * gain_lin, n=len(x))


def _voiced_speaker(
    f0_hz: float, formants_hz: tuple[float, float], *, seed: int = 0, seconds: float = 2.0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    phase = 2.0 * np.pi * np.cumsum(f0_hz * (1.0 + 0.01 * np.sin(2.0 * np.pi * 5.0 * t))) / FS
    sig = np.zeros_like(t)
    for k in range(1, 45):
        fk = k * f0_hz
        if fk >= FS / 2.0 * 0.94:
            break
        env = 1.0 + sum(3.0 * np.exp(-0.5 * ((fk - fm) / 140.0) ** 2) for fm in formants_hz)
        sig += (env / k) * np.sin(k * phase)
    return (sig + 0.01 * rng.standard_normal(len(t))).astype(np.float64)


def _tilt_sensitive_encoder(audio: np.ndarray, fs: int) -> np.ndarray:
    """Synthetic speaker encoder equally sensitive to broadband tilt and speaker harmonic/formant peaks."""
    bands = SI.band_levels_db(audio, fs, bands=16)
    bands_centered = bands - np.mean(bands)
    bands_norm = bands_centered / max(float(np.linalg.norm(bands_centered)), 1e-12)

    spec = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
    freqs = np.fft.rfftfreq(len(audio), d=1.0 / fs)
    log_s = np.log1p(spec)
    kernel = np.ones(41) / 41.0
    detail = log_s - np.convolve(log_s, kernel, mode="same")
    edges = np.linspace(120.0, 3600.0, 33)
    fine = np.array(
        [float(detail[(freqs >= edges[i]) & (freqs < edges[i + 1])].max()) for i in range(32)],
        dtype=np.float64,
    )
    fine_centered = fine - np.mean(fine)
    fine_norm = fine_centered / max(float(np.linalg.norm(fine_centered)), 1e-12)
    return np.concatenate([bands_norm, fine_norm])


def test_mood_projection_recovers_same_speaker_cosine_and_keeps_impostor_low() -> None:
    rng = np.random.default_rng(42)
    dim = 192
    q, _ = np.linalg.qr(rng.standard_normal((dim, 8)))
    spk_a, spk_b, spk_c = q[:, 0], q[:, 1], q[:, 2]
    mood_dirs = {"whisper": q[:, 3], "excited": q[:, 4], "tired": q[:, 5]}

    bare_a = [{"voice": "spk_a", "emb": spk_a + 0.03 * rng.standard_normal(dim)} for _ in range(12)]
    takes_a = []
    for mood, mdir in mood_dirs.items():
        for _ in range(10):
            takes_a.append(
                {"voice": "spk_a", "mood": mood, "emb": spk_a + 1.4 * mdir + 0.03 * rng.standard_normal(dim)}
            )

    basis, centroid_a = SI.fit_voice_mood_subspace(takes_a, bare_a, voice="spk_a")
    assert basis.shape == (dim, 3)

    strong_same = spk_a + 2.0 * mood_dirs["whisper"] + 0.03 * rng.standard_normal(dim)
    impostor_b = spk_b + 0.5 * mood_dirs["whisper"] + 0.03 * rng.standard_normal(dim)
    impostor_c = spk_c + 0.03 * rng.standard_normal(dim)

    raw_same = float(SI.cosine_similarity(strong_same, centroid_a))
    proj_same = float(SI.mood_projected_cosine(strong_same, centroid_a, basis))
    proj_imp_b = float(SI.mood_projected_cosine(impostor_b, centroid_a, basis))
    proj_imp_c = float(SI.mood_projected_cosine(impostor_c, centroid_a, basis))

    assert raw_same < 0.55
    assert proj_same > 0.90
    assert abs(proj_imp_b) < 0.25
    assert abs(proj_imp_c) < 0.25


def test_eq_match_audio_and_spectrum_remove_tilt_while_preserving_speaker_identity() -> None:
    spk_a_ref = _voiced_speaker(130.0, (550.0, 1750.0), seed=1)
    spk_a_same = _voiced_speaker(130.0, (550.0, 1750.0), seed=2)
    spk_b_imp = _voiced_speaker(240.0, (950.0, 2600.0), seed=3)

    spk_a_tilted = _tilt_audio(spk_a_same, FS, 7.5)
    spk_b_tilted = _tilt_audio(spk_b_imp, FS, 7.5)

    same_scores = SI.score_eq_matched_pair(spk_a_tilted, spk_a_ref, FS, _tilt_sensitive_encoder)
    imp_scores = SI.score_eq_matched_pair(spk_b_tilted, spk_a_ref, FS, _tilt_sensitive_encoder)

    assert same_scores["max_band_diff_before_db"] > 4.0
    assert same_scores["max_band_diff_after_db"] < 0.5
    assert same_scores[SI.COL_EQ_MATCH] > same_scores[SI.COL_RAW] + 0.15
    assert same_scores[SI.COL_EQ_MATCH] > 0.85
    assert same_scores[SI.COL_EQ_MATCH] - imp_scores[SI.COL_EQ_MATCH] > 0.25

    # Spectrum interface removes broadband tilt while preserving within-band speaker harmonic comb structure.
    freqs = np.linspace(0.0, 8000.0, 1025)
    tilt_lin = np.where(freqs <= 0.0, 1.0, np.power(10.0, (-6.0 * np.log2(np.maximum(freqs, 50.0) / 1000.0)) / 20.0))
    ref_spec = 0.05 + sum(
        (2.0 / (1.0 + 0.05 * k)) * np.exp(-0.5 * ((freqs - k * 130.0) / 14.0) ** 2) for k in range(1, 55)
    )
    imp_spec = 0.05 + sum(
        (2.0 / (1.0 + 0.05 * k)) * np.exp(-0.5 * ((freqs - k * 240.0) / 14.0) ** 2) for k in range(1, 30)
    )

    tilted_same_spec = ref_spec * tilt_lin
    matched_same = SI.eq_match_spectrum(tilted_same_spec, ref_spec, freqs)
    matched_imp = SI.eq_match_spectrum(imp_spec * tilt_lin, ref_spec, freqs)

    raw_spec_cos = float(SI.cosine_similarity(tilted_same_spec, ref_spec))
    eq_same_cos = float(SI.cosine_similarity(matched_same, ref_spec))
    eq_imp_cos = float(SI.cosine_similarity(matched_imp, ref_spec))
    assert eq_same_cos > raw_spec_cos + 0.15
    assert eq_same_cos > 0.95
    assert eq_imp_cos < 0.70


def test_additive_columns_gate_helper_and_cli_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rng = np.random.default_rng(7)
    dim = 32
    q, _ = np.linalg.qr(rng.standard_normal((dim, 3)))
    spk, mdir = q[:, 0], q[:, 1]

    rows_path = tmp_path / "rows.jsonl"
    ecapa_path = tmp_path / "ecapa.jsonl"
    bare_path = tmp_path / "bare.jsonl"
    eq_scores_path = tmp_path / "eq_scores.jsonl"
    out_mp = tmp_path / "out_mp.jsonl"
    out_eq = tmp_path / "out_eq.jsonl"

    rows = [
        {"id": "t1", "voice": "v1", "mood": "whisper", "spk_sim": 0.48},
        {"id": "t2", "voice": "v1", "mood": "whisper", "spk_sim": 0.52},
        {"id": "t3", "voice": "v1", "mood": "whisper", "spk_sim": 0.55},
    ]
    ecapa_rows = [
        {"id": "b1", "emb": spk.tolist()},
        {"id": "t1", "emb": (spk + 1.8 * mdir).tolist()},
        {"id": "t2", "emb": (spk + 1.5 * mdir).tolist()},
    ]
    bare_rows = [{"id": "b1", "voice": "v1"}]
    eq_rows = [{"id": "t1", SI.COL_EQ_MATCH: 0.84}, {"id": "t2", SI.COL_EQ_MATCH: 0.81}]

    rows_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    ecapa_path.write_text("\n".join(json.dumps(r) for r in ecapa_rows) + "\n")
    bare_path.write_text("\n".join(json.dumps(r) for r in bare_rows) + "\n")
    eq_scores_path.write_text("\n".join(json.dumps(r) for r in eq_rows) + "\n")

    rc = SI.main(
        [
            "mood-proj",
            "--rows",
            str(rows_path),
            "--ecapa",
            str(ecapa_path),
            "--bare",
            str(bare_path),
            "--out",
            str(out_mp),
        ]
    )
    assert rc == 0
    mp_summary = json.loads(capsys.readouterr().out)
    assert mp_summary["columns"][SI.COL_MOOD_PROJ]["n"] == 2
    assert mp_summary["columns"][SI.COL_MOOD_PROJ]["pass_count"] == 2

    rc = SI.main(
        [
            "eq-match-column",
            "--rows",
            str(out_mp),
            "--scores",
            str(eq_scores_path),
            "--out",
            str(out_eq),
        ]
    )
    assert rc == 0
    eq_summary = json.loads(capsys.readouterr().out)
    assert eq_summary["columns"][SI.COL_EQ_MATCH]["n"] == 2
    assert eq_summary["columns"][SI.COL_EQ_MATCH]["median_delta_vs_raw"] > 0.25

    enriched = [json.loads(line) for line in out_eq.read_text().splitlines() if line.strip()]
    assert len(enriched) == 3
    assert enriched[2][SI.COL_MOOD_PROJ] is None and enriched[2][SI.COL_EQ_MATCH] is None

    g_raw = SI.check_speaker_identity_gate(enriched[0], min_cos=0.60, mode="raw")
    g_mp = SI.check_speaker_identity_gate(enriched[0], min_cos=0.60, mode="mood_proj")
    g_eq = SI.check_speaker_identity_gate(enriched[0], min_cos=0.60, mode="eq_match")
    g_fb = SI.check_speaker_identity_gate(enriched[2], min_cos=0.60, mode="eq_match")
    assert not g_raw["pass"] and g_mp["pass"] and g_eq["pass"]
    assert g_fb["used_fallback"] and g_fb["source_column"] == SI.COL_RAW and not g_fb["pass"]


def test_eq_match_edge_cases_silence_bounds_sample_rate_and_high_fs() -> None:
    speech = _voiced_speaker(140.0, (550.0, 1750.0), seed=9, seconds=1.0)
    zeros = np.zeros(FS, dtype=np.float64)
    dc = np.full(FS, 0.25, dtype=np.float64)

    # Zero-energy / DC silence safety: safe 0 dB no-op in both audio and spectrum APIs.
    assert np.all(SI.eq_gains_db(speech, zeros, FS) == 0.0)
    assert np.all(SI.eq_gains_db(zeros, speech, FS) == 0.0)
    assert np.all(SI.eq_gains_db(speech, dc, FS) == 0.0)
    assert np.array_equal(SI.eq_match_audio(speech, zeros, FS), speech)
    assert np.array_equal(SI.eq_match_audio(zeros, speech, FS), zeros)
    assert np.array_equal(SI.eq_match_audio(np.array([0.4]), np.array([0.4]), FS), np.array([0.4]))

    freqs = np.linspace(0.0, 8000.0, 257)
    mag = np.ones_like(freqs)
    assert np.array_equal(SI.eq_match_spectrum(mag, np.zeros_like(freqs), freqs), mag)
    assert np.array_equal(SI.eq_match_spectrum(np.zeros_like(freqs), mag, freqs), np.zeros_like(freqs))

    # High sample rate (48 kHz, nperseg=1024): band 0 has no direct FFT bin, interpolated PSD avoids -300 dB hole.
    fs48 = 48000
    t48 = np.arange(fs48) / fs48
    tone120 = np.sin(2.0 * np.pi * 120.0 * t48)
    lv48 = SI.band_levels_db(tone120, np.int64(fs48))
    assert lv48[0] > -60.0
    assert np.all(np.isfinite(SI.eq_match_audio(tone120, tone120, np.int64(fs48), power=np.float32(1.0))))

    # Sample-rate mismatch, bounds, unsorted frequency axis, and bool rejection fail closed.
    with pytest.raises(ValueError, match="sample_rate mismatch"):
        SI.eq_match_audio(speech, speech, 24000, ref_sample_rate=16000)
    with pytest.raises(ValueError, match="sample_rate mismatch"):
        SI.score_eq_matched_pair(speech, speech, 24000, _tilt_sensitive_encoder, ref_sample_rate=16000)
    with pytest.raises(ValueError, match="gain_clip_db"):
        SI.eq_gains_db(speech, speech, FS, gain_clip_db=1e5)
    with pytest.raises(ValueError, match="power"):
        SI.eq_gains_db(speech, speech, FS, power=1e5)
    with pytest.raises(ValueError, match="non-decreasing"):
        SI.eq_match_spectrum(mag[:4], mag[:4], np.array([3000.0, 1000.0, 2000.0, 4000.0]))
    with pytest.raises(ValueError, match="expected finite number"):
        SI.attach_eq_match_column([{"id": "x"}], {"x": True})  # type: ignore[dict-item]
