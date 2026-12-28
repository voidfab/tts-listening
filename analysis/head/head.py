"""Head contamination: sound in a render before its first word, measured, gated and trimmed.

A render that opens on a burst, a breath or a click, then a gap, then the line, sounds wrong before the voice has
said anything; a listener hears it as contamination and a preference call on that pair measures the head, not the
voice. This module finds it from the WAV and the first word's start (a forced aligner's), keeps it off every
listening page, and cuts it.

Two arms; a clip is flagged when either fires (the rule was set after the fact: a rule
written down before any aligner output existed failed its own calibration):

  aligner arm   t_w1 is the first word's start (Qwen3-ForcedAligner, the soft read after the monotonic repair:
                a row's `soft_ms[0]`). The head window is [0, t_w1 - ONSET_GUARD_S]; a window without one
                whole 20 ms frame is no head. head_rel_db = the loudest 20 ms RMS frame (10 ms hop) in the window minus
                the median of the clip's voiced frames. Flagged above HEAD_REL_DB_MAX: every
                renderer's opening silence sits at or below -60 dB on this scale (digital zero, or a torch decoder's
                noise floor), and every sound heard before a first word sat above -30 dB.
  burst arm     (`lead_burst`, no aligner) the first loud run (frames within 20 dB of the speech median) is shorter
                than 150 ms and is followed by at least 120 ms below that level, the gap starting before 600 ms. It
                catches the case the aligner cannot: a burst it takes for the first word's start (it then stretches
                the first word over the burst and the gap).

  head.py words QWEN.jsonl OUT.jsonl
        OUT rows {id, t_w1} from the aligner's rows (the id is the WAV's stem)
  head.py gate RUN [--words W.jsonl] [--renders SUB]
        adds head_rel_db, head_s, t_w1, head_arm and head_contamination to every row of RUN/gates.jsonl, and sets
        `gate` to "head" on a flagged row that no other gate failed, so a page builder that skips
        gated rows never plays it. A clip the words file does not cover is judged by
        the burst arm alone.
  head.py trim RUN --words W.jsonl --out DIR [--renders SUB] [--pad 0.05] [--fade 0.01]
        DIR/<id>.wav: each flagged render cut to its first word (or the end of the burst's gap, whichever is later)
        minus the pad, faded in; the rest are not copied

numpy only. Files only: nothing plays.
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np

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

FRAME_S = 0.02
HOP_S = 0.01
VAD_REL_DB = 30.0
VAD_FLOOR_DB = -60.0
ONSET_GUARD_S = 0.030  # the aligner's start may sit a little after the onset: the last 30 ms before it never count
HEAD_REL_DB_MAX = -40.0  # flag above this: the empty band between the silence floors (<= -60) and real heads (> -30)
LOUD_REL_DB = 20.0  # the secondary arm: "loud" is within 20 dB of the speech median
BURST_MAX_S = 0.15
GAP_MIN_S = 0.12
GAP_START_MAX_S = 0.60
TRIM_PAD_S = 0.05
TRIM_FADE_S = 0.01


# ---------------------------------------------------------------- audio


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with _sio.open_read_safe(path, "rb") as _fh, wave.open(_fh, "rb") as w:
        sr, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if width != 2:
        raise ValueError(f"{Path(path).name}: only 16-bit PCM is read here")
    return (np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0).reshape(-1, ch).mean(axis=1), sr


def write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    with _sio.open_write_atomic(path, "wb") as _fh, wave.open(_fh, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())


def frames_db(x: np.ndarray, sr: int) -> np.ndarray:
    """RMS per 20 ms frame on a 10 ms hop, dBFS; frame i covers [i * hop, i * hop + 20 ms)."""
    win, hop = max(1, int(FRAME_S * sr)), max(1, int(HOP_S * sr))
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(np.square(x[idx], dtype=np.float64), axis=1))
    return 20.0 * np.log10(np.maximum(rms, 1e-10))


def speech_level(db: np.ndarray) -> float:
    v = db > max(float(np.percentile(db, 95)) - VAD_REL_DB, VAD_FLOOR_DB)
    return float(np.median(db[v])) if v.any() else float(np.median(db))


# ---------------------------------------------------------------- the measure


def measure(x: np.ndarray, sr: int, t_w1: float | None) -> dict:
    """The head numbers for one clip; `head_rel_db` is None when there is no head window (or no word start)."""
    db = frames_db(x, sr)
    sp = speech_level(db)
    out = {"t_w1": None if t_w1 is None else round(float(t_w1), 3), "speech_db": round(sp, 2), "head_db": None,
           "head_rel_db": None, "head_s": None}
    if t_w1 is None:
        return out
    end = float(t_w1) - ONSET_GUARD_S
    n_whole = int(np.floor((end - FRAME_S) / HOP_S + 1e-9)) + 1 if end >= FRAME_S else 0
    out["head_s"] = round(max(0.0, end), 3)
    if n_whole <= 0:
        return out
    head = float(db[: min(n_whole, len(db))].max())
    out["head_db"] = round(head, 2)
    out["head_rel_db"] = round(head - sp, 2)
    return out


def flagged(m: dict, threshold: float = HEAD_REL_DB_MAX) -> bool:
    return m.get("head_rel_db") is not None and m["head_rel_db"] > threshold


def lead_gap_end(x: np.ndarray, sr: int) -> float | None:
    """The burst arm: when the clip opens on a short loud run (under BURST_MAX_S) followed by at least GAP_MIN_S
    below the loud level, starting before GAP_START_MAX_S, the time (s) the speech after that gap begins; else None."""
    db = frames_db(x, sr)
    loud = db > speech_level(db) - LOUD_REL_DB
    on = np.flatnonzero(loud)
    if not len(on):
        return None
    a = int(on[0])
    b = a
    while b < len(loud) and loud[b]:
        b += 1
    g = b
    while g < len(loud) and not loud[g]:
        g += 1
    if g >= len(loud):  # no speech after the "gap": the clip is one sound, not a head
        return None
    if (b - a) * HOP_S < BURST_MAX_S and (g - b) * HOP_S >= GAP_MIN_S and b * HOP_S < GAP_START_MAX_S:
        return round(g * HOP_S, 3)
    return None


def lead_burst(x: np.ndarray, sr: int) -> bool:
    return lead_gap_end(x, sr) is not None


def cut_point(x: np.ndarray, sr: int, t_w1: float | None) -> float | None:
    """Where the line begins: the first word's start or the end of a burst's gap, whichever is later."""
    g = lead_gap_end(x, sr)
    ts = [t for t in (t_w1, g) if t is not None]
    return max(ts) if ts else None


def trim(x: np.ndarray, sr: int, t_w1: float, pad_s: float = TRIM_PAD_S, fade_s: float = TRIM_FADE_S):
    """The clip from `t_w1` (where the line begins) minus `pad_s`, with a raised-cosine fade-in of `fade_s`; None when
    there is nothing before that point to cut."""
    cut = int(round((float(t_w1) - pad_s) * sr))
    if cut <= 0:
        return None
    y = np.array(x[cut:], dtype=np.float32, copy=True)
    nf = min(len(y), int(round(fade_s * sr)))
    if nf > 0:
        y[:nf] *= (0.5 - 0.5 * np.cos(np.pi * np.arange(nf) / nf)).astype(np.float32)
    return y


# ---------------------------------------------------------------- aligner rows


def first_word_starts(rows: list[dict]) -> dict[str, float]:
    """{id: t_w1 seconds} from the aligner's rows (`words_list`, `soft_ms`); a row without words is left out."""
    out = {}
    for r in rows:
        ms = r.get("soft_ms") or []
        if r.get("words_list") and ms:
            out[r.get("id") or Path(r["path"]).stem] = float(ms[0]) / 1000.0
    return out


def jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(x, parse_constant=_sio.reject_nonfinite) for x in _sio.read_text_safe(Path(path)).splitlines() if x.strip()]


def rows_of(path: Path) -> list[dict]:
    """The rows of a file a command was told to read: one that is not there is an error, never an empty answer."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path} is not there; this command reads it and does not make it")
    return jsonl(path)


def read_starts(path: Path) -> dict[str, float]:
    return {r["id"]: float(r["t_w1"]) for r in rows_of(path) if r.get("t_w1") is not None}


# ---------------------------------------------------------------- the gate


def judge(x: np.ndarray, sr: int, t_w1: float | None) -> dict:
    """The head fields a gates row carries: the aligner arm when a word start is known, OR the burst arm."""
    m = measure(x, sr, t_w1)
    by_aligner = t_w1 is not None and flagged(m)
    by_burst = lead_burst(x, sr)
    arm = "aligner" if by_aligner else "lead_burst" if by_burst or t_w1 is None else "aligner"
    return {"t_w1": m["t_w1"], "head_s": m["head_s"], "head_rel_db": m["head_rel_db"], "head_arm": arm,
            "head_contamination": bool(by_aligner or by_burst)}


def gate_run(run: Path, starts: dict[str, float], renders: str = "renders") -> dict:
    run = Path(run)
    rows = rows_of(run / "gates.jsonl")
    n = flagged_n = newly = no_words = 0
    for r in rows:
        p = run / renders / f"{r['id']}.wav"
        if not p.exists():
            continue
        x, sr = read_wav(p)
        t = starts.get(r["id"])
        no_words += t is None
        r.update(judge(x, sr, t))
        n += 1
        if r["head_contamination"]:
            flagged_n += 1
            if not r.get("gate"):
                r["gate"] = "head"
                newly += 1
    _sio.write_text_atomic(run / "gates.jsonl", "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
    return {"measured": n, "flagged": flagged_n, "newly_gated": newly, "no_words": no_words}


def trim_run(run: Path, starts: dict[str, float], out: Path, renders: str = "renders", pad_s: float = TRIM_PAD_S,
             fade_s: float = TRIM_FADE_S) -> dict:
    rows = rows_of(Path(run) / "gates.jsonl")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    done = 0
    for r in rows:
        if not r.get("head_contamination"):
            continue
        x, sr = read_wav(Path(run) / renders / f"{r['id']}.wav")
        t = cut_point(x, sr, starts.get(r["id"]))
        if t is None:
            continue
        y = trim(x, sr, t, pad_s, fade_s)
        if y is not None:
            write_wav(out / f"{r['id']}.wav", y, sr)
            done += 1
    return {"trimmed": done}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("words")
    w.add_argument("qwen", type=Path)
    w.add_argument("out", type=Path)
    g = sub.add_parser("gate")
    g.add_argument("run", type=Path)
    g.add_argument("--words", type=Path)
    g.add_argument("--renders", default="renders")
    t = sub.add_parser("trim")
    t.add_argument("run", type=Path)
    t.add_argument("--words", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--renders", default="renders")
    t.add_argument("--pad", type=float, default=TRIM_PAD_S)
    t.add_argument("--fade", type=float, default=TRIM_FADE_S)
    a = ap.parse_args(argv)
    try:
        return _run(a)
    except FileNotFoundError as err:
        print(f"head: {err}", file=sys.stderr)
        return 2


def _run(a: argparse.Namespace) -> int:
    if a.cmd == "words":
        starts = first_word_starts(rows_of(a.qwen))
        _sio.write_text_atomic(a.out, "".join(json.dumps({"id": k, "t_w1": round(v, 4)}, allow_nan=False) + "\n" for k, v in sorted(starts.items())))
        print(json.dumps({"words": len(starts)}, allow_nan=False))
        return 0
    starts = read_starts(a.words) if a.words else {}
    if a.cmd == "gate":
        print(json.dumps(gate_run(a.run, starts, a.renders), allow_nan=False))
        return 0
    print(json.dumps(trim_run(a.run, starts, a.out, a.renders, a.pad, a.fade), allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
