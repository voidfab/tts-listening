# _shelf, _highpass and their constants are ported from ebur128_init_filter in libebur128 1.2.6's ebur128/ebur128.c and
# changed (C to Python; the two stages kept apart), https://github.com/jiixyj/libebur128 at
# 67b33abe1558160ed76ada1322329b0e9e058b02, MIT, Copyright (c) 2011 Jan Kokemüller.
"""Level matching for the arena's pages: every clip on a page at one loudness, by gain alone. Standard library only.

A louder clip tends to win a preference call whatever its voice is, so a page that compares voices plays them at one
loudness. `arena.level_clips` measures each clip, picks one common target and writes a gain-only copy of each clip
(the original render is never touched). The measure is the integrated loudness of ITU-R BS.1770-4 (LUFS: the K-weighting filter,
400 ms blocks with 75 % overlap, the absolute gate at -70 LUFS and the relative gate 10 LU under the ungated mean) or a
plain RMS level (dBFS). The common target is the asked-for level, lowered when needed so that no clip's peak passes
the ceiling after its gain: every clip gets the same loudness and none clips.

The K-weighting coefficients are computed for the clip's own sample rate from the filter's analog parameters (the
derivation and code of libebur128, named in the header), so 24 kHz renders need no resampling; at 48 kHz they
equal the published coefficients.

WAV in and out: mono or interleaved PCM, 16-bit. Nothing plays.
"""

from __future__ import annotations

import array
import errno
import math
import os
import secrets
import stat
import sys
import wave
from pathlib import Path, PurePosixPath

ABS_GATE = -70.0
REL_GATE = -10.0
BLOCK_S = 0.4
STEP_S = 0.1
FLOOR_DB = -120.0
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)

# The analog parameters of BS.1770's K-weighting: a high shelf (stage 1) and a high pass (stage 2).
SHELF = {"gain_db": 3.999843853973347, "q": 0.7071752369554196, "fc": 1681.974450955533}
HIGHPASS = {"q": 0.5003270373238773, "fc": 38.13547087602444}


def _shelf(sr: int) -> tuple[list[float], list[float]]:
    """Stage 1 by the bilinear transform with prewarping; at 48 kHz it gives BS.1770's published coefficients."""
    k = math.tan(math.pi * SHELF["fc"] / sr)
    q = SHELF["q"]
    vh = 10 ** (SHELF["gain_db"] / 20)
    vb = vh ** 0.4996667741545416
    a0 = 1 + k / q + k * k
    b = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0]
    return b, [1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]


def _highpass(sr: int) -> tuple[list[float], list[float]]:
    """Stage 2 (the RLB high pass): numerator 1, -2, 1 as published."""
    k = math.tan(math.pi * HIGHPASS["fc"] / sr)
    q = HIGHPASS["q"]
    a0 = 1 + k / q + k * k
    return [1.0, -2.0, 1.0], [1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]


def _biquad(x: list[float], b: list[float], a: list[float]) -> list[float]:
    b0, b1, b2 = b
    _, a1, a2 = a
    y, x1, x2, y1, y2 = [], 0.0, 0.0, 0.0, 0.0
    for v in x:
        out = b0 * v + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1, y2, y1 = x1, v, y1, out
        y.append(out)
    return y


def _db(power: float) -> float:
    return 10 * math.log10(power) if power > 0 else FLOOR_DB


def integrated_lufs(samples, sr: int) -> float:
    """BS.1770-4 integrated loudness of a mono signal in [-1, 1] (one channel, weight 1)."""
    x = [float(v) for v in samples]
    y = _biquad(_biquad(x, *_shelf(sr)), *_highpass(sr))
    sq = [v * v for v in y]
    n, step = int(round(BLOCK_S * sr)), int(round(STEP_S * sr))
    if len(sq) < n:  # shorter than one gating block: the ungated mean
        return -0.691 + _db(sum(sq) / max(len(sq), 1))
    acc = [0.0]
    for v in sq:
        acc.append(acc[-1] + v)
    z = [(acc[i + n] - acc[i]) / n for i in range(0, len(sq) - n + 1, step)]
    kept = [p for p in z if -0.691 + _db(p) > ABS_GATE]
    if not kept:
        return FLOOR_DB
    rel = -0.691 + _db(sum(kept) / len(kept)) + REL_GATE
    kept = [p for p in kept if -0.691 + _db(p) > rel]
    return -0.691 + _db(sum(kept) / len(kept))


def rms_db(samples) -> float:
    x = [float(v) for v in samples]
    return _db(sum(v * v for v in x) / max(len(x), 1))


def peak_db(samples) -> float:
    p = max((abs(float(v)) for v in samples), default=0.0)
    return 20 * math.log10(p) if p > 0 else FLOOR_DB


def _guard_wav_path(path: Path | str, *, field: str = "WAV input") -> Path:
    raw = os.fspath(path)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"refused empty {field} path")
    if "\x00" in raw or any(ord(ch) < 0x20 for ch in raw):
        raise ValueError(f"refused invalid {field} path")
    p = Path(raw)
    if ".." in PurePosixPath(raw.replace("\\", "/")).parts or ".." in p.parts:
        raise ValueError(f"refused path traversal ('..') for {field}: {p.name}")
    if p.is_symlink():
        raise ValueError(f"refused symlink {field}: {p.name}")
    anchor = Path(p.anchor) if p.anchor else None
    for anc in p.parents:
        if (anchor is not None and (anc == anchor or anc.parent == anchor)) or anc == Path("."):
            continue
        if anc.is_symlink():
            raise ValueError(f"refused symlink ancestor for {field}: {anc.name}")
    return p


def _same_path(a: Path, b: Path) -> bool:
    try:
        if a.exists() and b.exists():
            return os.path.samefile(a, b)
    except OSError:
        pass
    return a.resolve(strict=False) == b.resolve(strict=False)


def read_pcm16(path: Path) -> tuple[list[int], int, int]:
    """(interleaved int16 samples, sample rate, channels)."""
    p = _guard_wav_path(path)
    try:
        fd = os.open(p, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"refused symlink WAV input: {p.name}") from None
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{p.name}: expected regular WAV file")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            with wave.open(fh, "rb") as w:
                width, comp = w.getsampwidth(), w.getcomptype()
                if width != 2 or comp != "NONE":
                    raise ValueError(f"{p.name}: level match reads 16-bit PCM WAV only")
                sr, ch, nframes = w.getframerate(), w.getnchannels(), w.getnframes()
                if sr <= 0 or ch <= 0 or nframes <= 0:
                    raise ValueError(
                        f"{p.name}: invalid or empty WAV (rate={sr}, channels={ch}, frames={nframes})"
                    )
                expected_bytes = nframes * ch * width
                if expected_bytes > st.st_size:
                    raise ValueError(
                        f"{p.name}: truncated PCM payload (expected {expected_bytes} bytes, file is {st.st_size} bytes)"
                    )
                raw = w.readframes(nframes)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) != expected_bytes:
        raise ValueError(f"{p.name}: truncated PCM payload (expected {expected_bytes} bytes, got {len(raw)})")
    pcm = array.array("h")
    pcm.frombytes(raw)
    if sys.byteorder != "little":
        pcm.byteswap()
    return list(pcm), sr, ch


def _mono(pcm: list[int], ch: int) -> list[float]:
    if ch == 1:
        return [v / 32768.0 for v in pcm]
    return [sum(pcm[i:i + ch]) / (ch * 32768.0) for i in range(0, len(pcm), ch)]


def measure(path: Path, method: str) -> dict:
    pcm, sr, ch = read_pcm16(path)
    x = _mono(pcm, ch)
    lvl = integrated_lufs(x, sr) if method == "lufs" else rms_db(x)
    return {"level_db": lvl, "peak_db": peak_db(v / 32768.0 for v in pcm)}


def write_gain(src: Path, dst: Path, gain_db: float) -> int:
    """A copy of SRC with every sample times 10^(gain/20), rounded; returns how many samples hit full scale."""
    if isinstance(gain_db, bool) or not isinstance(gain_db, (int, float)) or not math.isfinite(gain_db):
        raise ValueError(f"gain_db must be a finite number, got {gain_db!r}")
    src_safe = _guard_wav_path(src, field="WAV input")
    dst_safe = _guard_wav_path(dst, field="WAV output")
    if _same_path(src_safe, dst_safe):
        raise ValueError(f"refused in-place WAV overwrite: {dst_safe.name}")
    if dst_safe.exists() and not dst_safe.is_file():
        raise ValueError(f"refused non-regular WAV output: {dst_safe.name}")
    pcm, sr, ch = read_pcm16(src_safe)
    k, clipped, out = 10 ** (gain_db / 20), 0, []
    for v in pcm:
        y = int(round(v * k))
        if y > 32767 or y < -32768:
            clipped += 1
            y = max(-32768, min(32767, y))
        out.append(y)
    payload = _pack(out)
    dst_safe.parent.mkdir(parents=True, exist_ok=True)
    if dst_safe.parent.is_symlink():
        raise ValueError(f"refused symlink ancestor for WAV output: {dst_safe.parent.name}")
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
        if dst_safe.is_symlink():
            raise ValueError(f"refused symlink WAV output: {dst_safe.name}")
        if _same_path(src_safe, dst_safe):
            raise ValueError(f"refused in-place WAV overwrite: {dst_safe.name}")
        os.replace(tmp, dst_safe)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return clipped


def _pack(vals: list[int]) -> bytes:
    a = array.array("h", vals)
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


def target_for(levels: dict[str, dict], target: float, ceiling: float) -> float:
    """The asked-for target, lowered until every clip's peak stays at or under the ceiling after its gain."""
    room = min((ceiling - m["peak_db"] + m["level_db"] for m in levels.values()), default=target)
    return math.floor(min(target, room) * 100) / 100  # floored: the ceiling holds after rounding
