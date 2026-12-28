from __future__ import annotations

import array
import json
import math
import random
import sys
import wave
from pathlib import Path

import pytest

from voicetune import head_contamination_gate as hcg

SR = 24000


def _write_wav_i16(path: Path, samples: list[float], sample_rate: int = SR, channels: int = 1) -> Path:
    pcm = array.array("h")
    for s in samples:
        clamped = max(-1.0, min(1.0, s))
        val = max(-32768, min(32767, int(round(clamped * 32767.0))))
        for _ in range(channels):
            pcm.append(val)
    if sys.byteorder == "big":
        pcm.byteswap()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def _voiced_segment(duration_s: float, sample_rate: int = SR, amp: float = 0.35, f0: float = 170.0) -> list[float]:
    n = int(round(duration_s * sample_rate))
    fade = min(n // 5, int(round(0.008 * sample_rate)))
    out: list[float] = []
    for i in range(n):
        t = i / sample_rate
        sig = (
            0.55 * math.sin(2.0 * math.pi * f0 * t)
            + 0.30 * math.sin(2.0 * math.pi * 2.0 * f0 * t + 0.3)
            + 0.15 * math.sin(2.0 * math.pi * 3.0 * f0 * t + 0.9)
        )
        env = 1.0
        if fade > 0 and i < fade:
            env = i / fade
        elif fade > 0 and i >= n - fade:
            env = (n - 1 - i) / fade
        out.append(amp * env * sig)
    return out


def _silence(duration_s: float, sample_rate: int = SR) -> list[float]:
    return [0.0] * int(round(duration_s * sample_rate))


def _noise(duration_s: float, sample_rate: int = SR, amp: float = 0.02, seed: int = 11) -> list[float]:
    rng = random.Random(seed)
    n = int(round(duration_s * sample_rate))
    return [rng.uniform(-amp, amp) for _ in range(n)]


def test_clean_leading_silence_passes_aligned_and_envelope(tmp_path: Path) -> None:
    samples = _silence(0.40) + _voiced_segment(0.60, amp=0.35)
    wav = _write_wav_i16(tmp_path / "clip_clean.wav", samples)
    loaded, sr = hcg.read_wav_mono(wav)

    aligned = hcg.detect_head_contamination(loaded, sr, first_word_onset_s=0.40)
    assert aligned["passed"] is True
    assert aligned["pass"] is True
    assert aligned["reason"] == "clean"
    assert aligned["onset_source"] == "aligned"
    assert aligned["contaminated_ms"] == 0.0
    assert aligned["burst_count"] == 0
    assert aligned["first_burst_s"] is None
    assert aligned["speech_rms_dbfs"] > -20.0
    assert aligned["head_to_speech_db"] < -50.0
    json.dumps(aligned, allow_nan=False)

    envelope = hcg.detect_head_contamination(loaded, sr)
    assert envelope["passed"] is True
    assert envelope["reason"] == "clean"
    assert envelope["onset_source"] == "envelope"
    assert envelope["first_word_onset_s"] == pytest.approx(0.40, abs=0.02)
    assert envelope["burst_count"] == 0


def test_loud_pre_word_click_fails_as_head_click(tmp_path: Path) -> None:
    head = _silence(0.40)
    click_start = int(0.12 * SR)
    for k in range(int(0.003 * SR)):
        head[click_start + k] = 0.75 * math.sin(math.pi * k / (0.003 * SR))
    samples = head + _voiced_segment(0.60, amp=0.35)
    wav = _write_wav_i16(tmp_path / "clip_click.wav", samples)
    loaded, sr = hcg.read_wav_mono(wav)

    for onset in (0.40, None):
        res = hcg.detect_head_contamination(loaded, sr, first_word_onset_s=onset)
        assert res["passed"] is False
        assert res["reason"] == "head_click"
        assert res["burst_count"] == 1
        assert res["first_burst_s"] == pytest.approx(0.12, abs=0.015)
        assert res["pre_word_peak_dbfs"] > -5.0
        assert 10.0 <= res["contaminated_ms"] <= 30.0


def test_detached_pre_word_syllable_fails_as_pre_word_speech_burst(tmp_path: Path) -> None:
    samples = (
        _silence(0.06)
        + _voiced_segment(0.09, amp=0.30, f0=195.0)
        + _silence(0.25)
        + _voiced_segment(0.65, amp=0.35, f0=170.0)
    )
    wav = _write_wav_i16(tmp_path / "clip_burst.wav", samples)
    loaded, sr = hcg.read_wav_mono(wav)

    aligned = hcg.detect_head_contamination(loaded, sr, first_word_onset_s=0.40)
    assert aligned["passed"] is False
    assert aligned["reason"] == "pre_word_speech_burst"
    assert aligned["burst_count"] == 1
    assert aligned["first_burst_s"] == pytest.approx(0.06, abs=0.015)
    assert aligned["contaminated_ms"] >= 70.0
    assert aligned["head_to_speech_db"] > -15.0

    envelope = hcg.detect_head_contamination(loaded, sr)
    assert envelope["passed"] is False
    assert envelope["reason"] == "pre_word_speech_burst"
    assert envelope["onset_source"] == "envelope"
    assert envelope["first_word_onset_s"] == pytest.approx(0.40, abs=0.025)
    assert envelope["burst_count"] == 1


def test_elevated_pre_word_noise_floor_fails_as_elevated_head_noise(tmp_path: Path) -> None:
    samples = _noise(0.40, amp=0.045, seed=29) + _voiced_segment(0.60, amp=0.35)
    wav = _write_wav_i16(tmp_path / "clip_noise.wav", samples)
    loaded, sr = hcg.read_wav_mono(wav)

    for onset in (0.40, None):
        res = hcg.detect_head_contamination(loaded, sr, first_word_onset_s=onset)
        assert res["passed"] is False
        assert res["reason"] == "elevated_head_noise"
        assert res["pre_word_rms_dbfs"] > -36.0
        assert res["head_to_speech_db"] > -25.0
        assert res["contaminated_ms"] >= 300.0


def test_batch_audit_cli_exit_codes_and_malformed_wav_guards(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clean_wav = _write_wav_i16(tmp_path / "clean.wav", _silence(0.35) + _voiced_segment(0.55, amp=0.35))
    click_head = _silence(0.35)
    click_head[int(0.10 * SR)] = 0.85
    click_wav = _write_wav_i16(tmp_path / "click.wav", click_head + _voiced_segment(0.55, amp=0.35))
    noise_wav = _write_wav_i16(tmp_path / "noise.wav", _noise(0.35, amp=0.04, seed=5) + _voiced_segment(0.55, amp=0.35))

    empty_wav = tmp_path / "empty.wav"
    empty_wav.write_bytes(b"")
    malformed_wav = tmp_path / "malformed.wav"
    malformed_wav.write_bytes(b"RIFF\x10\x00\x00\x00WAVEfmt truncated")
    zero_frames_wav = _write_wav_i16(tmp_path / "zero_frames.wav", [])

    for bad in (empty_wav, malformed_wav, zero_frames_wav):
        with pytest.raises(ValueError):
            hcg.read_wav_mono(bad)
    with pytest.raises(ValueError):
        hcg.detect_head_contamination([], SR)
    with pytest.raises(ValueError):
        hcg.detect_head_contamination([0.0, float("nan")], SR)

    manifest_path = tmp_path / "manifest.jsonl"
    rows = [
        {"id": "c_clean", "path": clean_wav.name, "first_word_onset_s": 0.35},
        {"id": "c_click", "path": click_wav.name, "first_word_onset_s": 0.35},
        {"id": "c_noise", "path": noise_wav.name, "first_word_onset_s": 0.35},
        {"id": "c_bad", "path": malformed_wav.name, "first_word_onset_s": 0.35},
    ]
    manifest_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    report = hcg.audit_render_dir_heads(manifest_path)
    assert report["total"] == 4
    assert report["passed_count"] == 1
    assert report["failed_count"] == 3
    assert report["pass_rate"] == pytest.approx(0.25)
    assert report["passed"] is False
    assert report["reason_counts"] == {
        "clean": 1,
        "elevated_head_noise": 1,
        "head_click": 1,
        "invalid_audio": 1,
    }
    assert len(report["worst_offenders"]) == 3
    assert report["worst_offenders"][0]["id"] == "c_bad"

    rc_clean = hcg.main(["check", str(clean_wav), "--first-word-onset-s", "0.35"])
    out_clean = json.loads(capsys.readouterr().out)
    assert rc_clean == 0
    assert out_clean["passed"] is True
    assert out_clean["reason"] == "clean"

    rc_click = hcg.main(["check", str(click_wav), "--first-word-onset-s", "0.35"])
    out_click = json.loads(capsys.readouterr().out)
    assert rc_click == 1
    assert out_click["passed"] is False
    assert out_click["reason"] == "head_click"

    rc_malformed = hcg.main(["check", str(malformed_wav)])
    out_malformed = json.loads(capsys.readouterr().out)
    assert rc_malformed == 1
    assert out_malformed["passed"] is False
    assert out_malformed["reason"] == "invalid_audio"

    report_out = tmp_path / "out" / "head_report.json"
    rc_audit = hcg.main(["audit", str(manifest_path), "--out", str(report_out)])
    out_audit = json.loads(capsys.readouterr().out)
    assert rc_audit == 1
    assert out_audit["failed_count"] == 3
    assert json.loads(report_out.read_text(encoding="utf-8"))["total"] == 4

    clean_manifest = tmp_path / "clean_manifest.json"
    clean_manifest.write_text(json.dumps([{"id": "only_clean", "path": clean_wav.name}]), encoding="utf-8")
    rc_audit_ok = hcg.main(["audit", str(clean_manifest)])
    out_audit_ok = json.loads(capsys.readouterr().out)
    assert rc_audit_ok == 0
    assert out_audit_ok["passed"] is True
    assert out_audit_ok["pass_rate"] == 1.0


def test_audit_reads_a_folder_given_by_a_relative_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    renders = tmp_path / "run" / "renders"
    renders.mkdir(parents=True)
    _write_wav_i16(renders / "clean.wav", [*_silence(0.35), *_voiced_segment(0.6)])
    monkeypatch.chdir(tmp_path)
    for arg in ("run/renders", "run/renders/", str(renders)):
        assert hcg.main(["audit", arg]) == 0, arg
        out = json.loads(capsys.readouterr().out)
        assert out["reason_counts"] == {"clean": 1}
    # a base folder is for a manifest's paths; it never moves the clips a folder scan found
    assert hcg.audit_render_dir_heads("run/renders", base_dir="elsewhere")["passed_count"] == 1
