"""The planted defect of an arena page's attention call: a copy of a take with one defect a listener cannot miss.

An attention call plays a take against a copy of itself with one defect planted in it; the page's key gives the copy
the defect's role and the call `expect` = that role (arena_key.py), so a listener who hears it passes the check.
An early page planted a 3 ms damped click at 30 ms, in the take's leading digital silence, at
0.6 x its peak, and the listener did not mark it. A check nobody hears checks nothing. Three milliseconds is short,
and the first tens of ms of a clip are where a page's play() starts and where an output device that slept through
the silence before it (a Bluetooth sink, some USB interfaces) wakes up, so a defect there may never reach the ear.

The default is a dropout: DROPOUT_MS (150 ms) of the take set to silence, inside speech that starts at or after
MIN_AT_S (0.35 s), with RAMP_MS raised-cosine ramps at both ends. Why a dropout and not a louder click:
  - it removes part of a word, so it is heard as a skip at any volume and on any device, and a skip is the defect
    the next pages must catch;
  - it lands inside speech, after the part of playback a waking device can swallow;
  - it never raises the peak, so the arena's level match (gain only, under a -1 dBFS ceiling) keeps the pair at one
    loudness, where a loud click raises the copy's peak and can pull the page's common target down;
  - the ramps keep the cut itself free of a click, so the call tests the skip alone.
A click stays available (`--kind click`) for a page that asks about clicks: a CLICK_MS (40 ms) damped broadband
burst at CLICK_REL x the take's peak, added on speech. Either kind refuses a length under its MIN_MS: a check that
is too short to hear is refused before it reaches a page.

  arena_plant.py SRC.wav DST.wav [--kind dropout|click] [--at SECONDS] [--ms N] [--seed 1]
        writes DST (never over an existing file) and prints the key's side for it:
        {"role": "<kind>", "clip": "<DST stem>", "source": "<DST>", "plant": {kind, at_s, ms, ...}}

16-bit PCM WAV in and out, mono or interleaved (every channel gets the same defect). Standard library only. Nothing
plays.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import secrets
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import arena_level as level_mod  # noqa: E402

_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)

DEFAULT_KIND = "dropout"
DROPOUT_MS, CLICK_MS = 150.0, 40.0
MIN_MS = {"dropout": 100.0, "click": 30.0}
MIN_AT_S = 0.35  # after the clip's first third of a second: a page's start and a waking output device
RAMP_MS = 5.0
CLICK_REL = 0.6  # the burst's first-sample scale, against the take's own peak
FRAME_S = 0.01
SPEECH_REL_DB = -20.0  # a 10 ms frame is speech when it sits within 20 dB of the take's speech level (its p95 frame)
FLOOR_DB = -120.0


class PlantError(ValueError):
    """The defect cannot be planted audibly in this take: nothing is written."""


def _db(rms: float) -> float:
    return 20 * math.log10(rms) if rms > 0 else FLOOR_DB


def _frames_db(x: list[float], sr: int) -> list[float]:
    n = max(1, int(FRAME_S * sr))
    return [_db(math.sqrt(sum(v * v for v in x[i:i + n]) / len(x[i:i + n]))) for i in range(0, len(x), n)]


def speech_level_db(x: list[float], sr: int) -> float:
    """The take's speech level: the 95th percentile of its 10 ms frame levels."""
    f = sorted(_frames_db(x, sr))
    return f[min(len(f) - 1, int(0.95 * (len(f) - 1)))] if f else FLOOR_DB


def find_at(x: list[float], sr: int, ms: float, min_at_s: float = MIN_AT_S) -> int:
    """The first sample at or after min_at_s where the next `ms` milliseconds are all speech frames."""
    n = max(1, int(FRAME_S * sr))
    fdb = _frames_db(x, sr)
    level = speech_level_db(x, sr)
    speech = [d >= level + SPEECH_REL_DB for d in fdb]
    need = max(1, math.ceil(ms / 1000 / FRAME_S))
    for f in range(math.ceil(min_at_s * sr / n), len(speech) - need + 1):
        if all(speech[f:f + need]):
            return f * n
    raise PlantError(f"no {ms:g} ms of speech starts at or after {min_at_s:g} s: the defect would not land on speech")


def _mono(pcm: list[int], ch: int) -> list[float]:
    return [sum(pcm[i:i + ch]) / (ch * 32768.0) for i in range(0, len(pcm), ch)]


def plant_pcm(pcm: list[int], sr: int, ch: int = 1, kind: str = DEFAULT_KIND, at_s: float | None = None,
              ms: float | None = None, seed: int = 1) -> tuple[list[int], dict]:
    """(the planted copy's interleaved samples, the plant record). Raises PlantError."""
    if kind not in MIN_MS:
        raise PlantError(f"kind {kind!r}: plant knows {sorted(MIN_MS)}")
    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
        raise PlantError(f"sample rate must be a positive integer, got {sr!r}")
    if isinstance(ch, bool) or not isinstance(ch, int) or ch <= 0:
        raise PlantError(f"channels must be a positive integer, got {ch!r}")
    if ms is not None and (isinstance(ms, bool) or not isinstance(ms, (int, float)) or not math.isfinite(float(ms))):
        raise PlantError(f"ms must be a finite number, got {ms!r}")
    if at_s is not None and (isinstance(at_s, bool) or not isinstance(at_s, (int, float)) or not math.isfinite(float(at_s))):
        raise PlantError(f"at_s must be a finite number, got {at_s!r}")
    ms = float(ms if ms is not None else (DROPOUT_MS if kind == "dropout" else CLICK_MS))
    if ms < MIN_MS[kind]:
        raise PlantError(f"a {ms:g} ms {kind} is too short to be audible as a check (at least {MIN_MS[kind]:g} ms)")
    x = _mono(pcm, ch)
    at = find_at(x, sr, ms) if at_s is None else int(round(at_s * sr))
    n = int(round(ms * sr / 1000))
    if at < 0 or at + n > len(x):
        raise PlantError(f"the {kind} at {at / sr:.3f} s for {ms:g} ms runs past the take")
    level = speech_level_db(x, sr)
    seg = x[at:at + n]
    rec = {"kind": kind, "role": kind, "at_s": round(at / sr, 4), "ms": ms,
           "removed_rel_db" if kind == "dropout" else "on_rel_db":
               round(_db(math.sqrt(sum(v * v for v in seg) / n)) - level, 2)}
    out = list(pcm)
    if kind == "dropout":
        ramp = min(int(round(RAMP_MS * sr / 1000)), n // 2)
        rec["ramp_ms"] = RAMP_MS
        for i in range(n):
            if i < ramp:
                g = 0.5 * (1 + math.cos(math.pi * (i + 1) / ramp))
            elif i >= n - ramp:
                g = 0.5 * (1 - math.cos(math.pi * (i - (n - ramp) + 1) / ramp))
            else:
                g = 0.0
            for c in range(ch):
                k = (at + i) * ch + c
                out[k] = int(round(pcm[k] * g))
    else:
        peak = max((abs(v) for v in pcm), default=0)
        rng = random.Random(seed)
        tau = n / 3
        rec.update(rel_peak=CLICK_REL, seed=seed)
        for i in range(n):
            v = CLICK_REL * peak * rng.uniform(-1.0, 1.0) * math.exp(-i / tau)
            for c in range(ch):
                k = (at + i) * ch + c
                out[k] = max(-32768, min(32767, int(round(pcm[k] + v))))
    return out, rec


def plant(x: list[int], sr: int, kind: str = DEFAULT_KIND, at_s: float | None = None, ms: float | None = None,
          seed: int = 1) -> tuple[list[int], dict]:
    """plant_pcm for a mono take."""
    return plant_pcm(x, sr, 1, kind, at_s, ms, seed)


def plant_file(src: Path, dst: Path, kind: str = DEFAULT_KIND, at_s: float | None = None, ms: float | None = None,
               seed: int = 1) -> dict:
    """Write the planted copy of SRC to DST (refused when DST exists); returns the key's side for DST."""
    src_safe = level_mod._guard_wav_path(src, field="WAV input")
    dst_safe = level_mod._guard_wav_path(dst, field="WAV output")
    if level_mod._same_path(src_safe, dst_safe):
        raise PlantError(f"refused in-place overwrite: {dst_safe.name}")
    if dst_safe.is_symlink() or dst_safe.exists():
        raise PlantError(f"{dst_safe.name} exists: a planted copy is written beside a take, never over a file")
    pcm, sr, ch = level_mod.read_pcm16(src_safe)
    out, rec = plant_pcm(pcm, sr, ch, kind, at_s, ms, seed)
    payload = level_mod._pack(out)
    dst_safe.parent.mkdir(parents=True, exist_ok=True)
    if dst_safe.parent.is_symlink():
        raise PlantError(f"refused symlink ancestor for WAV output: {dst_safe.parent.name}")
    tmp = dst_safe.parent / f".{dst_safe.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW, 0o644)
    try:
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "wb") as fh:
            fd = -1
            with wave.open(fh, "wb") as w:
                w.setnchannels(ch)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(payload)
            fh.flush()
            os.fsync(fh.fileno())
        if dst_safe.is_symlink() or dst_safe.exists():
            raise PlantError(f"{dst_safe.name} exists: a planted copy is written beside a take, never over a file")
        os.replace(tmp, dst_safe)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return {"role": rec["role"], "clip": dst_safe.stem, "source": str(dst_safe), "plant": rec}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--kind", default=DEFAULT_KIND, choices=sorted(MIN_MS))
    ap.add_argument("--at", type=float, help="where the defect starts, in seconds (default: the first speech after "
                                             f"{MIN_AT_S:g} s)")
    ap.add_argument("--ms", type=float, help=f"its length (default {DROPOUT_MS:g} ms for a dropout, {CLICK_MS:g} for "
                                             "a click)")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    try:
        side = plant_file(a.src, a.dst, a.kind, a.at, a.ms, a.seed)
    except (PlantError, ValueError, TypeError, OSError) as err:
        print(f"refused: {err}", file=sys.stderr)
        return 2
    print(json.dumps(side, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
