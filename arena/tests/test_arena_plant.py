"""The attention call's planted defect: an audible default (a 150 ms dropout in speech), never a 3 ms click.

Synthetic tones only (no voice). Standard library only.

Run:
    uv run --no-project --with pytest pytest arena/tests/test_arena_plant.py -q
"""

from __future__ import annotations

import json
import math
import sys
import wave
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import arena_key as ak  # noqa: E402
import arena_plant as ap  # noqa: E402

SR = 24000


def tone(seconds: float, amp: float = 0.4, hz: float = 220.0) -> list[int]:
    """A speech-like tone: a carrier under a 4 Hz syllable envelope that never falls silent."""
    n = int(seconds * SR)
    return [int(32767 * amp * (0.6 + 0.4 * math.sin(2 * math.pi * 4 * i / SR)) * math.sin(2 * math.pi * hz * i / SR))
            for i in range(n)]


def silence(seconds: float) -> list[int]:
    return [0] * int(seconds * SR)


def write(path: Path, x: list[int], sr: int = SR) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"".join(int(v).to_bytes(2, "little", signed=True) for v in x))
    return path


def read(path: Path) -> list[int]:
    with wave.open(str(path), "rb") as w:
        raw = w.readframes(w.getnframes())
    return [int.from_bytes(raw[i:i + 2], "little", signed=True) for i in range(0, len(raw), 2)]


def test_the_default_is_an_audible_dropout_inside_speech():
    x = silence(0.1) + tone(1.5)
    y, rec = ap.plant(x, SR)
    assert rec["kind"] == rec["role"] == "dropout" and rec["ms"] == 150.0 and ap.DEFAULT_KIND == "dropout"
    at, n = int(round(rec["at_s"] * SR)), int(round(rec["ms"] * SR / 1000))
    ramp = int(round(rec["ramp_ms"] * SR / 1000))
    assert rec["at_s"] >= ap.MIN_AT_S  # after the part of playback a waking output device can swallow
    assert all(v == 0 for v in y[at + ramp: at + n - ramp])  # the middle of the dropout is silence
    assert y[:at] == x[:at] and y[at + n:] == x[at + n:] and len(y) == len(x)
    assert rec["removed_rel_db"] > -6.0  # what it removed was speech, at the clip's speech level


def test_the_dropout_waits_for_speech():
    x = silence(0.6) + tone(1.0)
    _, rec = ap.plant(x, SR)
    assert rec["at_s"] >= 0.6


def test_the_dropout_has_no_click_of_its_own():
    x = silence(0.1) + tone(1.5)
    y, rec = ap.plant(x, SR)
    at, n = int(round(rec["at_s"] * SR)), int(round(rec["ms"] * SR / 1000))

    def max_step(s):
        return max(abs(s[i + 1] - s[i]) for i in range(len(s) - 1))

    # the raised-cosine ramps add a little slope; a hard cut would add a step the size of the waveform itself
    assert max_step(y[at - 10: at + n + 10]) <= 1.5 * max_step(x[at - 10: at + n + 10])


def test_a_planted_defect_too_subtle_to_check_anything_is_refused():
    x = silence(0.1) + tone(1.5)
    with pytest.raises(ap.PlantError, match="audible"):
        ap.plant(x, SR, kind="click", ms=3.0)  # a 3 ms click nobody heard
    with pytest.raises(ap.PlantError, match="audible"):
        ap.plant(x, SR, kind="dropout", ms=50.0)


def test_no_speech_late_enough_is_refused():
    with pytest.raises(ap.PlantError, match="speech"):
        ap.plant(tone(0.3) + silence(1.0), SR)
    with pytest.raises(ap.PlantError, match="kind"):
        ap.plant(tone(1.0), SR, kind="hum")


def test_the_click_is_a_loud_broadband_burst_that_stays_in_range():
    x = silence(0.1) + tone(1.5)
    y, rec = ap.plant(x, SR, kind="click")
    assert rec["kind"] == "click" and 30.0 <= rec["ms"] <= 50.0
    at, n = int(round(rec["at_s"] * SR)), int(round(rec["ms"] * SR / 1000))
    added = [y[i] - x[i] for i in range(at, at + n)]
    assert max(abs(v) for v in added) >= 0.4 * max(abs(v) for v in x)
    assert all(-32768 <= v <= 32767 for v in y)
    assert y[:at] == x[:at] and y[at + n:] == x[at + n:]


def test_the_dropout_never_raises_the_peak():
    x = silence(0.1) + tone(1.5)
    y, _ = ap.plant(x, SR)
    assert max(abs(v) for v in y) <= max(abs(v) for v in x)


def test_cli_writes_the_copy_and_the_key_side(tmp_path, capsys):
    src = write(tmp_path / "take.wav", silence(0.1) + tone(1.5))
    dst = tmp_path / "take+dropout.wav"
    assert ap.main([str(src), str(dst)]) == 0
    side = json.loads(capsys.readouterr().out)
    assert side["role"] == "dropout" and side["plant"]["ms"] == 150.0 and side["clip"] == "take+dropout"
    y = read(dst)
    assert len(y) == len(read(src)) and y != read(src)
    assert ap.main([str(src), str(dst)]) == 2  # never over a file it (or anything) wrote


def test_the_plant_role_decodes_as_a_passing_attention_check():
    _, rec = ap.plant(silence(0.1) + tone(1.5), SR)
    key = {"schema": ak.KEY_SCHEMA, "name": "demo", "sitting": 1,
           "trials": [{"trial": "t001", "kind": "attention", "expect": rec["role"],
                       "a": {"role": "passed", "clip": "x"}, "b": {"role": rec["role"], "clip": "x+dropout"}}]}
    answers = {"schema": ak.ANSWERS_SCHEMA, "name": "demo", "sitting": 1,
               "answers": [{"trial": "t001", "kind": "pair", "heard": True, "answer": 1, "marked": True}]}
    assert ak.decode(key, answers)["summary"]["checks"] == {"pass": 1, "fail": 0, "unheard": 0}
