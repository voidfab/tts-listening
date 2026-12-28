"""Tests for the FCPXML 1.11 export: cumulative offsets and markers."""

from __future__ import annotations

import struct
import wave
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

from voicetune import listen_export


def _parse_fcpxml_seconds(raw: str) -> Fraction:
    assert raw.endswith("s")
    return Fraction(raw[:-1])


def _write_silent_wav(path: Path, duration_s: float, sample_rate_hz: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(round(duration_s * sample_rate_hz))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate_hz)
        w.writeframes(struct.pack(f"<{n_frames}h", *([0] * n_frames)))


def test_three_takes_export_fcpxml_with_cumulative_durations_and_markers() -> None:
    takes = [
        listen_export.BakeTake(
            take_id="take-01",
            path="renders/take 01 & a.wav",
            duration_s=1.5,
            label='Line 1 <Seed "A">',
            markers=(listen_export.TakeMarker(offset_s=0.5, label="breath & pause", note="clean <ok>"),),
        ),
        listen_export.BakeTake(
            take_id="take-02",
            path="renders/take_02.wav",
            duration_s=2.25,
            label="Line 1 Seed 'B'",
            markers=(listen_export.TakeMarker(offset_s=1.0, label="emphasis", kind="chapter"),),
        ),
        listen_export.BakeTake(
            take_id="take-03",
            path="renders/take_03.wav",
            duration_s=0.75,
            label="Line 2 Seed A",
        ),
    ]

    xml_text = listen_export.export_fcpxml(takes, project_name="Mood Bake & Review", fps=24.0)
    assert "<!DOCTYPE fcpxml>" in xml_text
    root = ET.fromstring(xml_text.split("<!DOCTYPE fcpxml>\n", 1)[1])
    assert root.attrib["version"] == "1.11"

    clips = root.findall(".//spine/asset-clip")
    assert len(clips) == 3

    expected_offsets = [Fraction(0), Fraction(3, 2), Fraction(15, 4)]
    expected_durations = [Fraction(3, 2), Fraction(9, 4), Fraction(3, 4)]
    for clip_el, exp_off, exp_dur in zip(clips, expected_offsets, expected_durations):
        assert _parse_fcpxml_seconds(clip_el.attrib["offset"]) == exp_off
        assert _parse_fcpxml_seconds(clip_el.attrib["duration"]) == exp_dur

    seq = root.find(".//sequence")
    assert seq is not None
    assert _parse_fcpxml_seconds(seq.attrib["duration"]) == Fraction(9, 2)
    assert clips[0].find("./marker[@value='breath & pause']") is not None
    assert clips[1].find("./chapter-marker[@value='emphasis']") is not None
