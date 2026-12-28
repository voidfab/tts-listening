"""The head-contamination gate on synthetic clips: digital silence, a burst, a gap, then tone-burst "speech".

No voice audio and no model. Run:
    uv run --with pytest --with numpy pytest analysis/head/tests -q
"""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import head as H  # noqa: E402

SR = 24000
RNG = np.random.default_rng(7)


def speech(dur: float, amp: float = 0.2) -> np.ndarray:
    """Tone-burst "words" of 0.25 s with 0.05 s junctions: a level the VAD calls voiced throughout."""
    t = np.arange(int(dur * SR)) / SR
    env = 0.6 + 0.4 * np.abs(np.sin(np.pi * t / 0.3))
    return (amp * env * np.sin(2 * np.pi * 150.0 * t)).astype(np.float32)


def noise(dur: float, amp: float) -> np.ndarray:
    return (amp * RNG.standard_normal(int(dur * SR))).astype(np.float32)


def zeros(dur: float) -> np.ndarray:
    return np.zeros(int(round(dur * SR)), np.float32)


def clip(*parts: np.ndarray) -> np.ndarray:
    return np.concatenate(parts).astype(np.float32)


# the renderer's opening (80 ms of digital zero), then speech straight away
CLEAN = clip(zeros(0.08), speech(1.6))
# the opening, a burst at about speech level, a near-silent gap, then speech at 0.36 s
BURST = clip(zeros(0.08), noise(0.08, 0.08), noise(0.20, 0.0005), speech(1.6))
# room tone under the gap only: quiet, never a contamination
ROOM = clip(zeros(0.08), noise(0.28, 0.0005), speech(1.6))


def test_clean_opening_is_digital_silence_and_never_flagged():
    m = H.measure(CLEAN, SR, t_w1=0.08)
    assert m["head_rel_db"] < -100  # the renderer's 80 ms of digital zero
    assert not H.flagged(m)
    assert H.measure(CLEAN, SR, t_w1=0.04)["head_rel_db"] is None  # no whole frame before the guard
    assert H.measure(CLEAN, SR, t_w1=None)["head_rel_db"] is None


def test_burst_before_the_first_word_is_flagged():
    m = H.measure(BURST, SR, t_w1=0.36)
    assert m["head_rel_db"] is not None and m["head_rel_db"] > H.HEAD_REL_DB_MAX
    assert H.flagged(m)
    assert m["head_s"] == pytest.approx(0.33, abs=0.011)


def test_room_tone_before_the_first_word_is_not_flagged():
    m = H.measure(ROOM, SR, t_w1=0.36)
    assert m["head_rel_db"] is not None and m["head_rel_db"] < -30
    assert not H.flagged(m)


def test_the_onset_guard_ignores_the_last_30_ms_before_the_word():
    """A word whose onset the aligner places 20 ms late: its first frames are speech, not a head."""
    m = H.measure(CLEAN, SR, t_w1=0.10)
    assert m["head_rel_db"] is None or not H.flagged(m)


def test_secondary_arm_sees_burst_then_gap_only():
    assert H.lead_burst(BURST, SR)
    assert not H.lead_burst(CLEAN, SR)
    assert not H.lead_burst(ROOM, SR)


def test_first_word_start_reads_the_soft_repaired_slot():
    rows = [{"id": "a", "path": "a.wav", "words_list": ["hi", "there"], "fixed_ms": [80.0, 160.0, 240.0, 400.0],
             "soft_ms": [352.5, 400.0, 420.0, 600.0]},
            {"id": "b", "path": "b.wav", "words_list": [], "fixed_ms": [], "soft_ms": []}]
    starts = H.first_word_starts(rows)
    assert starts == {"a": pytest.approx(0.3525)}


def test_trim_cuts_to_the_word_minus_a_pad_with_a_fade_in():
    y = H.trim(BURST, SR, t_w1=0.36, pad_s=0.05, fade_s=0.01)
    cut = int(round((0.36 - 0.05) * SR))
    assert len(y) == len(BURST) - cut
    assert abs(float(y[0])) < 1e-6  # the fade starts at zero
    np.testing.assert_array_equal(y[int(0.01 * SR):], BURST[cut + int(0.01 * SR):])
    assert H.trim(CLEAN, SR, t_w1=0.04) is None  # nothing before the pad to cut


def _write(path: Path, x: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def test_gate_marks_gates_jsonl_so_no_page_plays_a_flagged_clip(tmp_path):
    run = tmp_path / "run"
    (run / "renders").mkdir(parents=True)
    _write(run / "renders" / "bad.wav", BURST)
    _write(run / "renders" / "good.wav", CLEAN)
    _write(run / "renders" / "slow.wav", BURST)
    rows = [{"id": "bad", "gate": None, "wer": 0.0}, {"id": "good", "gate": None, "wer": 0.0},
            {"id": "slow", "gate": "too_slow", "wer": 0.0}]
    (run / "gates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    words = tmp_path / "words.jsonl"
    words.write_text("".join(json.dumps({"id": i, "t_w1": t}) + "\n" for i, t in
                             (("bad", 0.36), ("good", 0.08), ("slow", 0.36))))
    out = H.gate_run(run, H.read_starts(words))
    assert out == {"measured": 3, "flagged": 2, "newly_gated": 1, "no_words": 0}
    got = {r["id"]: r for r in map(json.loads, (run / "gates.jsonl").read_text().splitlines())}
    assert got["bad"]["gate"] == "head" and got["bad"]["head_contamination"] is True
    assert got["good"]["gate"] is None and got["good"]["head_contamination"] is False
    assert got["slow"]["gate"] == "too_slow" and got["slow"]["head_contamination"] is True


def test_gate_run_without_words_falls_back_to_the_secondary_arm(tmp_path):
    run = tmp_path / "run"
    (run / "renders").mkdir(parents=True)
    _write(run / "renders" / "bad.wav", BURST)
    _write(run / "renders" / "good.wav", CLEAN)
    (run / "gates.jsonl").write_text("".join(json.dumps({"id": i, "gate": None}) + "\n" for i in ("bad", "good")))
    out = H.gate_run(run, {})
    assert out["no_words"] == 2 and out["flagged"] == 1
    got = {r["id"]: r for r in map(json.loads, (run / "gates.jsonl").read_text().splitlines())}
    assert got["bad"]["gate"] == "head" and got["bad"]["head_arm"] == "lead_burst"


@pytest.mark.parametrize("cmd", [["gate"], ["trim", "--out", "OUT"]])
def test_a_run_with_no_gates_file_is_an_error_not_a_zero(tmp_path, capsys, cmd):
    run, words = tmp_path / "run", tmp_path / "words.jsonl"
    (run / "renders").mkdir(parents=True)
    _write(run / "renders" / "bad.wav", BURST)
    words.write_text(json.dumps({"id": "bad", "t_w1": 0.36}) + "\n")
    argv = [cmd[0], str(run), "--words", str(words), *(str(tmp_path / "out") if a == "OUT" else a for a in cmd[1:])]
    assert H.main(argv) == 2
    got = capsys.readouterr()
    assert got.out == "" and "gates.jsonl" in got.err
    assert not (run / "gates.jsonl").exists(), "no empty file is left behind"
    (run / "gates.jsonl").write_text(json.dumps({"id": "bad"}) + "\n")
    argv[3] = str(tmp_path / "typo.jsonl")
    assert H.main(argv) == 2, "a words file that is not there is not an empty one"
    assert "typo.jsonl" in capsys.readouterr().err


def test_a_burst_the_aligner_takes_for_the_first_word_is_still_flagged():
    """Seen in calibration: the aligner put the first word on the burst (t_w1 = 0.08 s) and stretched it over the gap,
    so the head window held only the renderer's digital zero. The burst arm catches it."""
    j = H.judge(BURST, SR, t_w1=0.08)
    assert j["head_rel_db"] < -100
    assert j["head_contamination"] and j["head_arm"] == "lead_burst"
    assert not H.judge(CLEAN, SR, t_w1=0.08)["head_contamination"]


def test_the_cut_point_is_past_the_gap_when_the_aligner_anchors_on_the_burst():
    assert H.cut_point(BURST, SR, 0.08) == pytest.approx(0.36, abs=0.011)
    assert H.cut_point(BURST, SR, None) == pytest.approx(0.36, abs=0.011)
    assert H.cut_point(CLEAN, SR, 0.08) == 0.08
    assert H.cut_point(CLEAN, SR, None) is None


def test_the_threshold_sits_between_the_silence_floor_and_a_heard_head():
    """A torch decoder's opening sits near -60 dB under speech (not digital zero): never flagged."""
    floor = clip(noise(0.08, 0.2 * 10 ** (-62 / 20)), speech(1.6))
    assert not H.judge(floor, SR, t_w1=0.08)["head_contamination"]
    blob = clip(noise(0.06, 0.08), zeros(0.5), speech(1.6))  # the 0.6B engine's blob, then its leading silence
    j = H.judge(blob, SR, t_w1=0.56)
    assert j["head_contamination"] and j["head_arm"] == "aligner"
