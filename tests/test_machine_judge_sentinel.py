"""Tests for the WORLD-vocoded must-lose sentinel and sliding mid-clip artifact tagger.

Pure Python stdlib (zero numpy).
"""

from __future__ import annotations

import array
import json
import math
import random
import wave
from pathlib import Path

import pytest

from voicetune import machine_judge_sentinel as mjs


def _voiced_segment(
    n: int,
    sr: int,
    *,
    f0: float = 165.0,
    amp: float = 0.42,
    fade_ms: float = 15.0,
) -> list[float]:
    fade = min(n // 2, max(1, int(round(sr * fade_ms / 1000.0))))
    out: list[float] = []
    for i in range(n):
        t = i / sr
        sig = (
            0.55 * math.sin(2.0 * math.pi * f0 * t)
            + 0.30 * math.sin(2.0 * math.pi * (2.0 * f0) * t + 0.3)
            + 0.15 * math.sin(2.0 * math.pi * (3.0 * f0) * t + 0.9)
        )
        env = 1.0
        if i < fade:
            env = 0.5 - 0.5 * math.cos(math.pi * i / fade)
        elif i >= n - fade:
            env = 0.5 - 0.5 * math.cos(math.pi * (n - 1 - i) / fade)
        out.append(amp * env * sig)
    return out


def _clean_two_clause_utterance(sr: int = 24000) -> list[float]:
    """2.0 s utterance: clean silence edges, two voiced clauses, silent mid-clip pause at 0.85-1.25 s."""
    lead_silence = [0.0] * int(0.35 * sr)
    clause_a = _voiced_segment(int(0.50 * sr), sr, f0=165.0, amp=0.45)
    mid_pause = [0.0] * int(0.40 * sr)
    clause_b = _voiced_segment(int(0.40 * sr), sr, f0=180.0, amp=0.45)
    tail_silence = [0.0] * int(0.35 * sr)
    return lead_silence + clause_a + mid_pause + clause_b + tail_silence


def _write_pcm16_wav(path: Path, samples: list[float], sr: int) -> None:
    pcm = array.array("h", [max(-32768, min(32767, int(round(v * 32767.0)))) for v in samples])
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# ---------------------------------------------------------------- WORLD-vocoded must-lose sentinel tests


def test_machine_judge_run_without_world_sentinel_fails_closed() -> None:
    rows = [
        {"id": "clip-01", "role": "reference", "score": 3.85},
        {"id": "clip-01~cand", "role": "candidate", "score": 3.92},
        {"id": "clip-01~tilt+3", "role": "canary", "canary_edit": "tilt+3", "canary_of": "clip-01", "score": 3.81},
    ]
    report = mjs.check_world_sentinel(rows)
    assert report["pass"] is False
    assert report["passed"] is False
    assert report["refusal_code"] == "missing_world_sentinel"
    assert report["sentinel_count"] == 0
    assert report["canary_count"] == 1

    with pytest.raises(mjs.MachineJudgeSentinelError, match="missing_world_sentinel") as exc_info:
        mjs.enforce_world_sentinel(rows)
    assert exc_info.value.report is not None
    assert exc_info.value.report["pass"] is False


def test_machine_judge_non_world_sentinel_cannot_satisfy_world_sentinel_gate() -> None:
    rows = [
        {"id": "clip-01", "role": "reference", "score": 3.85},
        {"id": "clip-01~mp3", "role": "must_lose_sentinel", "vocoder": "mp3", "reference_id": "clip-01", "score": 2.10},
    ]
    report = mjs.check_world_sentinel(rows)
    assert report["pass"] is False
    assert report["refusal_code"] == "missing_world_sentinel"


def test_machine_judge_sentinel_winning_or_tying_fails_closed() -> None:
    # Degraded WORLD sentinel beats the clean reference -> fail closed.
    winning_rows = [
        {"id": "clip-01", "role": "reference", "score": 3.80},
        {"id": "clip-01~tilt+3", "role": "canary", "canary_edit": "tilt+3", "canary_of": "clip-01", "score": 3.75},
        mjs.build_world_sentinel_row("clip-01", score=3.95),
    ]
    win_rep = mjs.check_world_sentinel(winning_rows)
    assert win_rep["pass"] is False
    assert win_rep["refusal_code"] == "sentinel_failed_to_lose"
    assert win_rep["failing_sentinels"] == ["clip-01~world_vocoded"]
    with pytest.raises(mjs.MachineJudgeSentinelError, match="sentinel_failed_to_lose"):
        mjs.enforce_world_sentinel(winning_rows)

    # Exact tie also fails closed.
    tie_rows = [
        {"id": "clip-01", "role": "reference", "score": 3.80},
        mjs.build_world_sentinel_row("clip-01", score=3.80),
    ]
    tie_rep = mjs.check_world_sentinel(tie_rows, min_loss_margin=0.0)
    assert tie_rep["pass"] is False
    assert tie_rep["refusal_code"] == "sentinel_failed_to_lose"

    # Loss margin smaller than required floor (0.02 < 0.05) fails closed.
    tiny_margin_rows = [
        {"id": "clip-01", "role": "reference", "score": 3.80},
        mjs.build_world_sentinel_row("clip-01", score=3.78),
    ]
    margin_rep = mjs.check_world_sentinel(tiny_margin_rows, min_loss_margin=0.05)
    assert margin_rep["pass"] is False
    assert margin_rep["refusal_code"] == "sentinel_margin_too_small"

    # Explicitly marked winner fails closed even with a lower score.
    marked_winner = [
        {"id": "clip-01", "role": "reference", "score": 3.80},
        mjs.build_world_sentinel_row("clip-01", score=2.34, extra={"won": True}),
    ]
    mark_rep = mjs.check_world_sentinel(marked_winner)
    assert mark_rep["pass"] is False
    assert mark_rep["refusal_code"] == "sentinel_marked_winner"


def test_machine_judge_valid_losing_world_sentinel_passes_and_supports_pitch_fp0_and_wer() -> None:
    # SOTA-MOS canonical shape: clean reference 3.82 vs WORLD-vocoded sentinel 2.34 beside canary.
    rows = [
        {"id": "clip-01", "role": "reference", "score": 3.82},
        {"id": "clip-01~cand", "role": "candidate", "score": 3.91},
        {"id": "clip-01~tilt+3", "role": "canary", "canary_edit": "tilt+3", "canary_of": "clip-01", "score": 3.79},
        mjs.build_world_sentinel_row("clip-01", score=2.34),
    ]
    rep = mjs.enforce_world_sentinel(rows, require_canary=True, max_sentinel_score=3.20)
    assert rep["pass"] is True
    assert rep["passed"] is True
    assert rep["refusal_code"] is None
    assert rep["sentinel_count"] == 1
    assert rep["canary_count"] == 1
    assert rep["checked_pairs"][0]["loss_margin"] == pytest.approx(1.48)
    assert rep["checked_pairs"][0]["lost"] is True

    # canary.py's pitch_fp0 WORLD round-trip shape with lower-is-better metric (e.g. distance / WER).
    wer_rows = [
        {"id": "line-07", "wer": 0.04},
        {
            "id": "line-07~pitch_fp0",
            "role": "must_lose_sentinel",
            "canary_edit": "pitch_fp0",
            "canary_of": "line-07",
            "wer": 0.19,
        },
    ]
    wer_rep = mjs.enforce_world_sentinel(wer_rows, score_key="wer", higher_is_better=False, min_loss_margin=0.05)
    assert wer_rep["pass"] is True
    assert wer_rep["checked_pairs"][0]["loss_margin"] == pytest.approx(0.15)


def test_machine_judge_sentinel_rejects_dangling_reference_and_non_finite_scores() -> None:
    dangling = [
        {"id": "clip-01", "score": 3.80},
        mjs.build_world_sentinel_row("missing-ref", score=2.10),
    ]
    assert mjs.check_world_sentinel(dangling)["refusal_code"] == "missing_sentinel_reference"

    bad_score = [
        {"id": "clip-01", "score": float("nan")},
        mjs.build_world_sentinel_row("clip-01", score=2.10),
    ]
    assert mjs.check_world_sentinel(bad_score)["refusal_code"] == "invalid_score"


# ---------------------------------------------------------------- Sliding mid-clip artifact tagger tests


def test_judge_sliding_windows_clean_utterance_passes_without_false_positives() -> None:
    sr = 24000
    clean = _clean_two_clause_utterance(sr)
    report = mjs.tag_sliding_windows(clean, sr, edge_s=0.30, window_s=0.25, hop_s=0.10)

    assert report["pass"] is True
    assert report["passed"] is True
    assert report["edge_only_pass"] is True
    assert report["mid_clip_caught"] is False
    assert report["windows_scanned"] >= 10
    assert report["edge_findings"] == []
    assert report["mid_findings"] == []
    assert report["findings"] == []


def test_judge_sliding_windows_catches_interior_click_missed_by_edge_only_tagging() -> None:
    sr = 24000
    wav = _clean_two_clause_utterance(sr)
    # Inject a sharp interior mouth click at 1.05 s (deep inside the mid-clip pause, far from 0.30 s edges).
    click_pos = int(1.05 * sr)
    wav[click_pos] = 0.55
    wav[click_pos + 1] = -0.45
    wav[click_pos + 2] = 0.30

    report = mjs.tag_sliding_windows(wav, sr, edge_s=0.30, window_s=0.25, hop_s=0.10)
    assert report["edge_only_pass"] is True
    assert report["edge_findings"] == []
    assert report["pass"] is False
    assert report["mid_clip_caught"] is True

    click_hits = [f for f in report["mid_findings"] if f["kind"] == "click"]
    assert len(click_hits) >= 1
    for hit in click_hits:
        assert hit["region"] == "mid"
        assert isinstance(hit["window_index"], int) and hit["window_index"] >= 0
        assert hit["start_s"] <= 1.05 <= hit["end_s"]
        assert hit["end_s"] > hit["start_s"]


def test_judge_sliding_windows_catches_interior_breath_missed_by_edge_only_tagging(tmp_path: Path) -> None:
    sr = 24000
    wav = _clean_two_clause_utterance(sr)
    # Inject a 220 ms unvoiced breath in the mid-clip pause [0.92 s, 1.14 s], far from 0.30 s edges.
    rng = random.Random(20261210)
    start = int(0.92 * sr)
    dur = int(0.22 * sr)
    prev = 0.0
    for i in range(dur):
        # Mildly high-pass filtered breath noise (high ZCR, low pitch periodicity, moderate amplitude).
        raw = rng.uniform(-1.0, 1.0)
        hp = raw - 0.65 * prev
        prev = raw
        taper = 0.5 - 0.5 * math.cos(math.pi * min(1.0, min(i, dur - 1 - i) / max(1.0, 0.02 * sr)))
        wav[start + i] += 0.055 * taper * hp

    wav_path = tmp_path / "mid_breath.wav"
    _write_pcm16_wav(wav_path, wav, sr)

    report = mjs.tag_wav_sliding_windows(wav_path, edge_s=0.30, window_s=0.25, hop_s=0.10)
    assert report["file"] == "mid_breath.wav"
    assert report["edge_only_pass"] is True
    assert report["edge_findings"] == []
    assert report["pass"] is False
    assert report["mid_clip_caught"] is True

    breath_hits = [f for f in report["mid_findings"] if f["kind"] == "breath"]
    assert len(breath_hits) >= 1
    assert any(h["start_s"] <= 1.03 <= h["end_s"] for h in breath_hits)
    for hit in breath_hits:
        assert hit["region"] == "mid"
        assert isinstance(hit["window_index"], int) and hit["window_index"] >= 0


def test_judge_sliding_windows_sed_frame_probs_catches_mid_clip_lip_smack_and_breath() -> None:
    classes = ("speech", "breath", "lip_smack")
    thresholds = {"speech": 0.5, "breath": 0.45, "lip_smack": 0.40}
    # 50 frames at 40 ms = 2.0 s clip. Edges [0, 0.30] and [1.70, 2.00] are clean.
    probs = [[0.9, 0.05, 0.02] for _ in range(50)]
    # Mid-clip breath around frame 20 (0.80 s) and lip_smack click around frame 32 (1.28 s).
    probs[20][1] = 0.82
    probs[21][1] = 0.78
    probs[32][2] = 0.71

    report = mjs.scan_frame_probs_sliding_windows(
        probs, classes, thresholds, frame_s=0.04, edge_s=0.30, window_s=0.28, hop_s=0.12
    )
    assert report["edge_only_pass"] is True
    assert report["pass"] is False
    assert report["mid_clip_caught"] is True
    kinds = {f["kind"] for f in report["mid_findings"]}
    assert kinds == {"breath", "click"}
    assert any(f["kind"] == "breath" and f["start_s"] <= 0.80 <= f["end_s"] for f in report["mid_findings"])
    assert any(f["kind"] == "click" and f["start_s"] <= 1.28 <= f["end_s"] for f in report["mid_findings"])


def test_judge_sentinel_cli_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad_file = tmp_path / "no_sentinel.json"
    bad_file.write_text(json.dumps([{"id": "clip-1", "score": 3.8}]), encoding="utf-8")
    assert mjs.main(["sentinel", str(bad_file)]) == 1
    out_bad = json.loads(capsys.readouterr().out)
    assert out_bad["refusal_code"] == "missing_world_sentinel"

    good_file = tmp_path / "with_sentinel.json"
    good_file.write_text(
        json.dumps([{"id": "clip-1", "score": 3.85}, mjs.build_world_sentinel_row("clip-1", score=2.34)]),
        encoding="utf-8",
    )
    assert mjs.main(["sentinel", str(good_file)]) == 0
    out_good = json.loads(capsys.readouterr().out)
    assert out_good["pass"] is True
