# Parts of this file are ported from other projects and changed (torch to numpy; one clip at a time):
#   Surround Sound (Ayush Kumar Bar, Promila Ghosh), https://github.com/theboringai-work/surround-sound at
#     e6a02a984833a02ee82ff771111be5c8c9917b36, Apache-2.0: class_runs, Tagger.frame_probs, Tagger.detect and the
#     threshold and low-ratio loading in Tagger.__init__ from sed/detector.py; log_mel's settings and scaling and
#     Tagger.forward from sed/model.py.
#   torchaudio 2.6.0, https://github.com/pytorch/audio at d8831425203385077a03c1d92cfbbe3bf2106008, BSD-2-Clause,
#     Copyright (c) 2017 Facebook Inc. (Soumith Chintala), All rights reserved: mel_fbank, _hz_to_mel and _mel_to_hz
#     from src/torchaudio/functional/functional.py, whose filter bank is adopted from librosa (ISC, Copyright (c)
#     2013--2026, librosa development team).
"""Non-verbal events at a render's edges: breaths, lip smacks, sighs and blobs in its first and last few hundred ms.

It can refuse a render or only report. It runs a small speech-event tagger (Surround Sound, Bar and Ghosh 2026,
arXiv 2610.14232: a 5.8M-parameter CNN + Transformer that gives 54 per-class probabilities every 40 ms) over a clip
and reports what it hears at the clip's head and tail, beside two energy rules that need no model: head.py's burst
arm (a short loud run, then a gap, before the line) and its mirror at the tail.

The tagger is a numpy port of upstream's inference code (the header names the parts; the upstream package needs torch,
torchaudio, scipy and ffmpeg, and none of it is installed or run). It reads the published weights
(`model.safetensors`, `config.json` and the two threshold profiles) from MODEL_DIR; the
weights are CC BY-NC-SA 4.0, so they are not in this repository. Its probabilities were
compared with a torch forward pass over the same weights (4e-6 apart at most).

  events.py tag MODEL_DIR WAV_OR_DIR... --out OUT.jsonl [--edge 0.3] [--profile sensitive]
        one row per clip: duration, the tagger's events, and for the head and the tail window the max probability of
        every edge class and the classes over their threshold (frame level and event level), plus the burst arms
  events.py gate RUN MODEL_DIR --engine 0.6b|1.7b [--renders SUB] [--edge 0.3] [--head-p P] [--tail-p P]
        [--no-refuse] [--out F]
        adds `nv_head`, `nv_tail` (tags over threshold in the edge windows), `nv_head_p` and `nv_tail_p` (their max
        probability over the edge classes), `nv_profile`, `nv_engine`, and the engine's action (ENGINE_ACTION). On
        the 0.6B the refusal: `nv_refuse` (true when `nv_head_p` is above REFUSE_HEAD_P or `nv_tail_p` above
        REFUSE_TAIL_P) and `nv_refuse_sides`; a refused row that no other gate failed gets `gate` = "nv_edge", and
        a page builder that skips gated rows never plays it. On the 1.7B a
        warning only: `nv_warn` and `nv_warn_sides` over the same thresholds, and the row still passes. `--engine`
        has no default. `--no-refuse` is the switch back to the diagnostic (columns only); `--out` writes the rows to
        another file and leaves RUN/gates.jsonl as it was.
  events.py calibrate --pos ROWS.jsonl... --neg ROWS.jsonl... [--budget 0.01] [--out REPORT.json]
        the thresholds from `tag` rows with an arm label: positives (renders with the bad opening) and negatives
        (clean renders). The head threshold is Neyman-Pearson: the most positives caught with at most BUDGET of the
        negatives refused, then the fewest negatives refused, then the midpoint of the widest such gap. The tail has
        no labeled positives: its threshold is the next 0.05 step above every clean tail. Rates come with Wilson 95 %
        intervals, in sample and held out (two folds by line parity: fit on one half of the lines, test on the other).
  events.py clips MODEL_DIR WAV_OR_DIR... --out FLAGS.jsonl [--edge 0.2]
        the clip-cutting check for training takes: flags a take whose first or last EDGE seconds carry a breath
        (breath, sigh, sniff, gasp), a click (lip_smack) or a blob (head.py's burst arm at the head; its mirror at the
        tail), or that is cut open (its first or last 50 ms within OPEN_REL_DB of its speech level: it starts or ends
        mid-sound, the cause of the 0.6B's opening blob), and says which edge and why

numpy only. Files only: nothing plays.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "head"))
import head as H  # noqa: E402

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

SR = 16000
N_FFT, WIN, HOP, N_MELS, F_MIN, F_MAX = 512, 400, 160, 64, 50.0, 8000.0
FRAME_S = 0.04  # one output token per 40 ms
WINDOW_S, INFER_HOP_S = 8.0, 2.0
MEDIAN_FRAMES = 5
MIN_DUR_S, GAP_INLINE_S, GAP_AMBIENT_S = 0.15, 0.30, 1.0
EDGE_S = 0.30
CLIP_EDGE_S = 0.20
OPEN_S = 0.05
# An edge is "open" when its 50 ms sits within 20 dB of the clip's speech level. Set post hoc on seven 0.6B
# reference clips: the three cut mid-sound read -2.9 to -9.1 dB, every clean edge -25.4 dB or lower.
OPEN_REL_DB = -20.0
# The classes a render's edge should never carry. `click` is not a trained class upstream (47 examples); lip_smack
# is the mouth click it has.
EDGE_CLASSES = ("breath", "sigh", "sniff", "gasp", "lip_smack", "cough", "throat_clear", "laugh", "yawn", "groan")
BREATH = ("breath", "sigh", "sniff", "gasp")
CLICK = ("lip_smack",)
PROFILES = {"sensitive": "thresholds_sensitive.json", "balanced": "thresholds.json"}
# The refusing gate. A render is
# refused when the max edge-class probability (5-frame median) in its first EDGE_S is above REFUSE_HEAD_P, or in its
# last EDGE_S above REFUSE_TAIL_P. `calibrate` fit both on labeled 0.6B renders: one reference's renders
# (the bad opening) against six clean-reference arms, with a 1 % false-refuse budget.
FALSE_REFUSE_BUDGET = 0.01
REFUSE_HEAD_P = 0.61
REFUSE_TAIL_P = 0.85
# What the gate does per engine. The thresholds were fit on the 0.6B's bad opening, so the
# 0.6B keeps the refusal. On the 1.7B they flag a breath after a one-word opener ("Done.", "Sorry,"); a listener heard 11
# flagged 1.7B openings against a passing take of the same mood and line and marked none of them: the 1.7B warns only.
ENGINE_ACTION = {"0.6b": "refuse", "1.7b": "warn"}


# ---------------------------------------------------------------- audio


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    """A 16- or 32-bit integer PCM WAV (channels averaged) or a headerless 16-bit 24 kHz mono `.pcm` (a
    raw stream)."""
    path = Path(path)
    if path.suffix == ".pcm":
        return np.frombuffer(_sio.read_bytes_safe(path), "<i2").astype(np.float32) / 32768.0, 24000
    with _sio.open_read_safe(path, "rb") as _fh, wave.open(_fh, "rb") as w:
        sr, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if width not in (2, 4):
        raise ValueError(f"{path.name}: only 16- and 32-bit integer PCM is read here")
    x = np.frombuffer(raw, "<i2" if width == 2 else "<i4").astype(np.float64) / float(2 ** (8 * width - 1))
    return x.reshape(-1, ch).mean(axis=1).astype(np.float32), sr


def resample(x: np.ndarray, sr: int, to: int = SR) -> np.ndarray:
    """Band-limited resampling in the frequency domain, for any rate pair (44.1 kHz references as well as 24 kHz
    renders): the clip is zero-padded by 250 ms on both sides (no wrap-around from tail to head), its spectrum is
    cut at the lower Nyquist with a raised-cosine taper over the top 10 % (a brick wall would ring into a silent
    head), and the padding is cut off again."""
    if sr == to:
        return np.asarray(x, np.float32)
    pad = int(0.25 * sr)
    xp = np.pad(np.asarray(x, np.float64), (pad, pad))
    n_out = int(round(len(xp) * to / sr))
    spec = np.fft.rfft(xp)
    f = np.fft.rfftfreq(len(xp), 1.0 / sr)
    nyq = min(sr, to) / 2.0
    lo = 0.9 * nyq
    w = np.where(f <= lo, 1.0, np.where(f >= nyq, 0.0, 0.5 + 0.5 * np.cos(np.pi * (f - lo) / (nyq - lo))))
    keep = n_out // 2 + 1
    y_spec = np.zeros(keep, complex)
    m = min(keep, len(spec))
    y_spec[:m] = (spec * w)[:m]
    y = np.fft.irfft(y_spec, n_out) * (n_out / len(xp))
    cut = int(round(pad * to / sr))
    return y[cut: cut + int(round(len(x) * to / sr))].astype(np.float32)


# ---------------------------------------------------------------- the front end (torchaudio MelSpectrogram, htk)


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, np.float64) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, np.float64) / 2595.0) - 1.0)


def mel_fbank(n_freqs: int = N_FFT // 2 + 1, n_mels: int = N_MELS, sr: int = SR, f_min: float = F_MIN,
              f_max: float = F_MAX) -> np.ndarray:
    """(n_freqs, n_mels) triangular filters on the HTK mel scale, no area norm: torchaudio's `melscale_fbanks`."""
    freqs = np.linspace(0, sr // 2, n_freqs)
    f_pts = _mel_to_hz(np.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), n_mels + 2))
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - freqs[:, None]
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    return np.maximum(0.0, np.minimum(down, up))


_FB = mel_fbank()
_WINDOW = np.zeros(N_FFT)
_WINDOW[(N_FFT - WIN) // 2: (N_FFT - WIN) // 2 + WIN] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / WIN)


def log_mel(x: np.ndarray) -> np.ndarray:
    """(n_mels, frames) of one 16 kHz window: centered reflect-padded STFT, power 2, mel, then the model's scaling."""
    x = np.asarray(x, np.float64)
    p = N_FFT // 2
    xp = np.pad(x, (p, p), mode="reflect")
    n = 1 + (len(xp) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(xp[idx] * _WINDOW, axis=1)) ** 2  # (frames, freqs)
    mel = (spec @ _FB).T
    db = 10.0 * np.log10(mel + 1e-9)
    return np.clip((db + 60.0) / 20.0, -1.0, 3.0).astype(np.float32)


# ---------------------------------------------------------------- weights


_DTYPES = {"F32": "<f4", "F16": "<f2", "F64": "<f8", "I64": "<i8", "I32": "<i4"}


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = _sio.read_bytes_safe(Path(path))
    (n,) = struct.unpack("<Q", raw[:8])
    head = json.loads(raw[8: 8 + n], parse_constant=_sio.reject_nonfinite)
    base = 8 + n
    out = {}
    for name, t in head.items():
        if name == "__metadata__":
            continue
        if t["dtype"] == "BF16":
            a, b = t["data_offsets"]
            u = np.frombuffer(raw[base + a: base + b], "<u2").astype(np.uint32) << 16
            out[name] = u.view(np.float32).reshape(t["shape"])
            continue
        a, b = t["data_offsets"]
        out[name] = np.frombuffer(raw[base + a: base + b], _DTYPES[t["dtype"]]).reshape(t["shape"])
    return out


# ---------------------------------------------------------------- the model


def _conv3x3(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: tuple[int, int]) -> np.ndarray:
    """x (C, M, T), w (O, C, 3, 3), padding 1, stride (freq, time) -> (O, M', T')."""
    c, m, t = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    sm, st = stride
    mo, to = (m - 1) // sm + 1, (t - 1) // st + 1
    cols = np.empty((c, 3, 3, mo, to), np.float32)
    for i in range(3):
        for j in range(3):
            cols[:, i, j] = xp[:, i: i + sm * (mo - 1) + 1: sm, j: j + st * (to - 1) + 1: st]
    y = w.reshape(w.shape[0], -1).astype(np.float32) @ cols.reshape(c * 9, mo * to)
    return (y + b[:, None]).reshape(-1, mo, to)


def _bn_relu(x: np.ndarray, p: dict, k: str) -> np.ndarray:
    scale = p[k + ".weight"] / np.sqrt(p[k + ".running_var"] + 1e-5)
    shift = p[k + ".bias"] - p[k + ".running_mean"] * scale
    return np.maximum(x * scale[:, None, None] + shift[:, None, None], 0.0)


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-5) * w + b


def _erf(x: np.ndarray) -> np.ndarray:
    """Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7): exact-GELU without scipy."""
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(
        -a * a)
    return s * y


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


class Tagger:
    """The Surround Sound SED network: 5 conv blocks (48-96-192 channels), a linear projection to 256, sinusoidal
    positions, 6 pre-norm Transformer encoder layers (8 heads, GELU, 1024 wide), a sigmoid per class every 40 ms."""

    STRIDES = ((1, 1), (2, 1), (2, 1), (2, 2), (2, 2))

    def __init__(self, model_dir: Path, profile: str = "sensitive"):
        model_dir = Path(model_dir)
        self.p = {k: np.asarray(v, np.float32) for k, v in read_safetensors(model_dir / "model.safetensors").items()
                  if not k.endswith("num_batches_tracked")}
        cfg = json.loads(_sio.read_text_safe(model_dir / "config.json"), parse_constant=_sio.reject_nonfinite)
        self.classes: list[str] = cfg["classes"]
        self.inline = set(cfg.get("inline_classes", []))
        self.profile = profile
        thr = json.loads(_sio.read_text_safe(model_dir / PROFILES[profile]), parse_constant=_sio.reject_nonfinite)
        dc = model_dir / "detect_config.json"
        self.low_ratio = float(thr.pop("_low_ratio", json.loads(_sio.read_text_safe(dc), parse_constant=_sio.reject_nonfinite).get("low_ratio", 0.6)
                                       if dc.exists() else 0.6))
        self.thr = np.array([float(thr.get(c, 0.5)) for c in self.classes])
        self.layers = 1 + max(int(k.split(".")[2]) for k in self.p if k.startswith("enc.layers."))
        self.heads = 8

    def forward(self, mel: np.ndarray) -> np.ndarray:
        """mel (n_mels, T) -> logits (T/4, classes)."""
        p = self.p
        x = mel[None].astype(np.float32)
        for i, stride in enumerate(self.STRIDES):
            k = f"front.{i}.net"
            x = _bn_relu(_conv3x3(x, p[f"{k}.0.weight"], p[f"{k}.0.bias"], stride), p, f"{k}.1")
            x = _bn_relu(_conv3x3(x, p[f"{k}.3.weight"], p[f"{k}.3.bias"], (1, 1)), p, f"{k}.4")
        c, m, t = x.shape
        h = x.transpose(2, 0, 1).reshape(t, c * m) @ p["proj.weight"].T + p["proj.bias"] + p["pe"][:t]
        d = h.shape[1]
        dh = d // self.heads
        for i in range(self.layers):
            k = f"enc.layers.{i}"
            z = _layer_norm(h, p[f"{k}.norm1.weight"], p[f"{k}.norm1.bias"])
            qkv = z @ p[f"{k}.self_attn.in_proj_weight"].T + p[f"{k}.self_attn.in_proj_bias"]
            q, kk, v = (qkv[:, j * d: (j + 1) * d].reshape(t, self.heads, dh).transpose(1, 0, 2) for j in range(3))
            a = q @ kk.transpose(0, 2, 1) / math.sqrt(dh)
            a = np.exp(a - a.max(-1, keepdims=True))
            a /= a.sum(-1, keepdims=True)
            o = (a @ v).transpose(1, 0, 2).reshape(t, d)
            h = h + o @ p[f"{k}.self_attn.out_proj.weight"].T + p[f"{k}.self_attn.out_proj.bias"]
            z = _layer_norm(h, p[f"{k}.norm2.weight"], p[f"{k}.norm2.bias"])
            f = _gelu(z @ p[f"{k}.linear1.weight"].T + p[f"{k}.linear1.bias"])
            h = h + f @ p[f"{k}.linear2.weight"].T + p[f"{k}.linear2.bias"]
        return h @ p["head.weight"].T + p["head.bias"]

    def frame_probs(self, x16: np.ndarray) -> np.ndarray:
        """(n_tokens, classes) on the 40 ms grid: 8 s windows every 2 s (zero-padded), overlaps averaged."""
        win, hop, step = int(WINDOW_S * SR), int(INFER_HOP_S * SR), int(FRAME_S * SR)
        n_tok = int(len(x16) / SR / FRAME_S) + 1
        acc = np.zeros((n_tok, len(self.classes)))
        cnt = np.zeros(n_tok)
        for t0 in range(0, max(1, len(x16) - win + hop), hop):
            seg = np.zeros(win, np.float32)
            piece = x16[t0: t0 + win]
            seg[: len(piece)] = piece
            pr = 1.0 / (1.0 + np.exp(-self.forward(log_mel(seg)).astype(np.float64)))
            g = t0 // step + np.arange(len(pr))
            ok = g < n_tok
            np.add.at(acc, g[ok], pr[ok])
            np.add.at(cnt, g[ok], 1)
        return acc / np.maximum(cnt, 1)[:, None]

    def detect(self, probs: np.ndarray) -> list[dict]:
        """Upstream's post-processing: a 5-frame median filter, per-class hysteresis runs, gap joins, a 150 ms floor."""
        sm = median5(probs)
        out = []
        for ci, name in enumerate(self.classes):
            gap = GAP_INLINE_S if name in self.inline else GAP_AMBIENT_S
            for s, e in class_runs(sm[:, ci], self.thr[ci], self.low_ratio, gap, MIN_DUR_S):
                out.append({"label": name, "start": round(s * FRAME_S, 2), "end": round(e * FRAME_S, 2),
                            "prob": round(float(sm[s:e, ci].mean()), 2)})
        return sorted(out, key=lambda e: (e["start"], e["label"]))


def median5(p: np.ndarray) -> np.ndarray:
    """A median over 5 frames along time with scipy.ndimage's default 'reflect' edges (d c b a | a b c d)."""
    r = MEDIAN_FRAMES // 2
    if len(p) == 0:
        return p
    idx = np.arange(-r, len(p) + r)
    n = len(p)
    idx = np.where(idx < 0, -idx - 1, idx)
    idx = np.where(idx >= n, 2 * n - idx - 1, idx)
    idx = np.clip(idx, 0, n - 1)
    win = np.stack([p[idx[i: i + n]] for i in range(MEDIAN_FRAMES)], axis=0)
    return np.median(win, axis=0)


def class_runs(p: np.ndarray, hi: float, low_ratio: float = 0.6, gap: float = 1.0,
               min_dur: float = MIN_DUR_S) -> list[tuple[int, int]]:
    """Frame runs [start, stop) of one class: a run starts above `hi` and continues above low_ratio * hi; runs closer
    than `gap` seconds join; runs under `min_dur` drop. `hi` above 1 switches the class off."""
    if hi > 1 or len(p) == 0 or p.max() <= hi:
        return []
    above = p > low_ratio * hi
    runs, i = [], 0
    while i < len(p):
        if above[i]:
            j = i
            while j < len(p) and above[j]:
                j += 1
            if (p[i:j] > hi).any():
                if runs and (i - runs[-1][1]) * FRAME_S <= gap:
                    runs[-1][1] = j
                else:
                    runs.append([i, j])
            i = j
        else:
            i += 1
    return [(s, e) for s, e in runs if (e - s) * FRAME_S >= min_dur - 1e-9]


# ---------------------------------------------------------------- the edges


def edge_tokens(n_tok: int, dur_s: float, edge_s: float) -> tuple[slice, slice]:
    """Token ranges whose 40 ms start lies in [0, edge) and in [dur - edge, dur)."""
    head = slice(0, min(n_tok, int(math.ceil(edge_s / FRAME_S - 1e-9))))
    t0 = max(0, int(math.floor(max(0.0, dur_s - edge_s) / FRAME_S + 1e-9)))
    tail = slice(min(t0, n_tok), min(n_tok, int(math.ceil(dur_s / FRAME_S - 1e-9))))
    return head, tail


def tail_burst(x: np.ndarray, sr: int) -> bool:
    """head.py's burst arm read backwards: the clip ENDS on a short loud run after a gap below the speech level."""
    return H.lead_burst(np.ascontiguousarray(x[::-1]), sr)


def edges(tagger: Tagger, x: np.ndarray, sr: int, edge_s: float = EDGE_S) -> dict:
    """The head and tail of one clip: per edge class the max smoothed and raw probability, the classes over threshold
    (frame level), the tagger's events that overlap the window (event level), and the two burst arms."""
    dur = len(x) / sr
    x16 = resample(x, sr)
    probs = tagger.frame_probs(x16)
    sm = median5(probs)
    events = tagger.detect(probs)
    hs, ts = edge_tokens(len(probs), dur, edge_s)
    ci = {c: tagger.classes.index(c) for c in EDGE_CLASSES if c in tagger.classes}
    out = {"dur_s": round(dur, 3), "edge_s": edge_s, "profile": tagger.profile, "events": events}
    for name, sl, lo, hi in (("head", hs, 0.0, edge_s), ("tail", ts, max(0.0, dur - edge_s), dur)):
        raw = {c: round(float(probs[sl, i].max()), 4) if sl.stop > sl.start else 0.0 for c, i in ci.items()}
        smo = {c: round(float(sm[sl, i].max()), 4) if sl.stop > sl.start else 0.0 for c, i in ci.items()}
        out[name] = {
            "p_raw": raw,
            "p": smo,
            "frame_tags": sorted(c for c, i in ci.items() if smo[c] > tagger.thr[i]),
            "raw_tags": sorted(c for c, i in ci.items() if raw[c] > tagger.thr[i]),
            "event_tags": sorted({e["label"] for e in events if e["label"] in ci and e["start"] < hi
                                  and e["end"] > lo}),
        }
    out["head"]["burst"] = H.lead_burst(x, sr)
    out["tail"]["burst"] = tail_burst(x, sr)
    out["head"]["open_rel_db"], out["tail"]["open_rel_db"] = open_edges(x, sr)
    return out


def open_edges(x: np.ndarray, sr: int) -> tuple[float, float]:
    """The first and the last OPEN_S of the clip, each as RMS dB relative to the clip's speech level (head.py's VAD
    median): near 0 the clip starts or ends mid-sound; a clean cut sits far below."""
    sp = H.speech_level(H.frames_db(x, sr))
    n = max(1, int(OPEN_S * sr))

    def rel(s: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(s, dtype=np.float64)))) if len(s) else 0.0
        return round(20.0 * math.log10(max(rms, 1e-10)) - sp, 2)

    return rel(x[:n]), rel(x[-n:])


def clip_flags(e: dict, open_rel_db: float = OPEN_REL_DB) -> dict:
    """The clip-cutting verdict for one take from its `edges` row: which edge carries a breath, a click or a blob,
    or is cut open (mid-sound)."""
    why = {}
    for side in ("head", "tail"):
        tags = set(e[side]["frame_tags"]) | set(e[side]["event_tags"])
        r = []
        r += [f"breath:{t}" for t in sorted(tags & set(BREATH))]
        r += [f"click:{t}" for t in sorted(tags & set(CLICK))]
        if e[side]["burst"]:
            r.append("blob:burst")
        if e[side].get("open_rel_db") is not None and e[side]["open_rel_db"] > open_rel_db:
            r.append("cut:open")
        if r:
            why[side] = r
    return {"flag": bool(why), "why": why}


def energy_edges(x: np.ndarray, sr: int) -> dict:
    """The model-free half of `edges`: the burst arms and the open-cut levels, with no tags. `clip_flags` reads it the
    same way, so a reference check runs where the tagger's weights are not installed."""
    hv, tv = open_edges(x, sr)
    side = {"frame_tags": [], "event_tags": []}
    return {"dur_s": round(len(x) / sr, 3), "head": {**side, "burst": H.lead_burst(x, sr), "open_rel_db": hv},
            "tail": {**side, "burst": tail_burst(x, sr), "open_rel_db": tv}}


def reference_check(files: list[Path], tagger: Tagger | None = None, edge_s: float = CLIP_EDGE_S) -> list[dict]:
    """The clip-cutting check over reference clips (a voice's registered reference, the clip an x-vector came from):
    one row a clip with its flag, the reasons per edge and the open-cut levels. Without a tagger only the energy rules
    speak (`tagger` false in the row). Reads the files; writes nothing."""
    rows = []
    for f in map(Path, files):
        x, sr = read_audio(f)
        e = edges(tagger, x, sr, edge_s) if tagger is not None else energy_edges(x, sr)
        rows.append({"file": f.name, "dur_s": round(len(x) / sr, 3), "tagger": tagger is not None, **clip_flags(e),
                     "head_open_rel_db": e["head"]["open_rel_db"], "tail_open_rel_db": e["tail"]["open_rel_db"]})
    return rows


# ---------------------------------------------------------------- the refusing gate and its calibration


def edge_p(row: dict, side: str) -> float:
    """The gate's score for one edge of a `tag` row: the max smoothed probability over the edge classes."""
    return float(max(row[side]["p"].values(), default=0.0))


def refuse_sides(head: float, tail: float, head_p: float = REFUSE_HEAD_P, tail_p: float = REFUSE_TAIL_P) -> list[str]:
    """The edges whose score is strictly above its threshold."""
    return [s for s, v, t in (("head", head, head_p), ("tail", tail, tail_p)) if v > t]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson score interval of k successes in n (95 % by default); (0, 1) for n = 0."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def pick_threshold(pos: list[float], neg: list[float], budget: float = FALSE_REFUSE_BUDGET) -> dict:
    """Neyman-Pearson on scores (refuse when score > t): among the gaps between adjacent distinct scores whose
    negatives refused stay within floor(budget * len(neg)), the most positives caught, then the fewest negatives
    refused, then the widest gap; t is that gap's midpoint, rounded to 2 decimals when the rounding stays inside it."""
    allowed = math.floor(budget * len(neg) + 1e-9)
    vals = sorted(set(pos) | set(neg))
    best = None
    for a, b in zip([min(vals) - 0.01, *vals], [*vals, 1.0]):
        if b <= a:
            continue
        t = (a + b) / 2
        fr = sum(v > t for v in neg)
        if fr > allowed:
            continue
        key = (sum(v > t for v in pos), -fr, b - a)
        if best is None or key > best[0]:
            best = (key, a, b, t)
    (catch, nfr, _), a, b, t = best
    r = round(t, 2)
    return {"t": r if a < r < b else round(t, 4), "gap": [round(a, 4), round(b, 4)], "catch": catch,
            "false_refuse": -nfr, "allowed": allowed}


def tail_threshold(neg: list[float], step: float = 0.05) -> float:
    """The next `step` strictly above every clean tail: with no labeled tail positives, the tail refuses only what
    no clean render reached."""
    return round((math.floor(max(neg) / step + 1e-9) + 1) * step, 4)


def _line(row: dict) -> int:
    m = re.search(r"-l(\d+)", row["id"])
    return int(m.group(1)) if m else 0


def _rates(pos: list[float], neg: list[float], t: float) -> dict:
    k, f = sum(v > t for v in pos), sum(v > t for v in neg)
    return {"catch": [k, len(pos)] if pos else None, "catch_ci": list(wilson(k, len(pos))) if pos else None,
            "false_refuse": [f, len(neg)], "false_refuse_ci": list(wilson(f, len(neg)))}


def calibrate(pos_rows: list[dict], neg_rows: list[dict], budget: float = FALSE_REFUSE_BUDGET) -> dict:
    """Both thresholds from labeled `tag` rows, with in-sample and held-out rates (see the module doc). A negative
    whose head burst arm fired is dropped: the energy rule says that clean-arm render carries a blob after all."""
    neg_kept = [r for r in neg_rows if not r["head"].get("burst")]
    pos_h = [edge_p(r, "head") for r in pos_rows]
    neg_h = [edge_p(r, "head") for r in neg_kept]
    neg_t = [edge_p(r, "tail") for r in neg_kept]
    head = pick_threshold(pos_h, neg_h, budget)
    tail_t = tail_threshold(neg_t)
    rep = {"budget": budget, "positives": len(pos_rows), "negatives": len(neg_kept),
           "negatives_dropped_burst": len(neg_rows) - len(neg_kept),
           "head": {"t": head["t"], "gap": head["gap"], **_rates(pos_h, neg_h, head["t"])},
           "tail": {"t": tail_t, **_rates([], neg_t, tail_t)}, "folds": []}
    held = {"head": [0, 0, 0, 0], "tail": [0, 0]}
    for parity in (1, 0):
        fit = [r for r in pos_rows + neg_kept if _line(r) % 2 == parity]
        lines = sorted({_line(r) for r in fit})
        fp = [edge_p(r, "head") for r in pos_rows if _line(r) % 2 == parity]
        fn = [r for r in neg_kept if _line(r) % 2 == parity]
        tp = [edge_p(r, "head") for r in pos_rows if _line(r) % 2 != parity]
        tn = [r for r in neg_kept if _line(r) % 2 != parity]
        th = pick_threshold(fp, [edge_p(r, "head") for r in fn], budget)["t"]
        tt = tail_threshold([edge_p(r, "tail") for r in fn])
        hr = _rates(tp, [edge_p(r, "head") for r in tn], th)
        tr = _rates([], [edge_p(r, "tail") for r in tn], tt)
        rep["folds"].append({"fit_lines": lines, "head_t": th, "tail_t": tt, "head": hr, "tail": tr})
        held["head"] = [held["head"][0] + hr["catch"][0], held["head"][1] + hr["catch"][1],
                        held["head"][2] + hr["false_refuse"][0], held["head"][3] + hr["false_refuse"][1]]
        held["tail"] = [held["tail"][0] + tr["false_refuse"][0], held["tail"][1] + tr["false_refuse"][1]]
    k, n, f, m = held["head"]
    rep["head"]["held_out"] = {"catch": [k, n], "catch_ci": list(wilson(k, n)), "false_refuse": [f, m],
                               "false_refuse_ci": list(wilson(f, m))}
    f, m = held["tail"]
    rep["tail"]["held_out"] = {"false_refuse": [f, m], "false_refuse_ci": list(wilson(f, m))}
    return rep


# ---------------------------------------------------------------- files


def collect(paths: list[Path]) -> list[Path]:
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.suffix in (".wav", ".pcm"))
        elif p.exists():
            out.append(p)
        else:
            raise FileNotFoundError(f"{p} is not there")
    return out


def tag_files(tagger: Tagger, files: list[Path], edge_s: float) -> list[dict]:
    rows = []
    for f in files:
        x, sr = read_audio(f)
        rows.append({"id": f.stem, "file": f.name, **edges(tagger, x, sr, edge_s)})
    return rows


def gate_run(run: Path, tagger: Tagger, renders: str = "renders", edge_s: float = EDGE_S, refuse: bool = True,
             head_p: float = REFUSE_HEAD_P, tail_p: float = REFUSE_TAIL_P, out: Path | None = None,
             engine: str = "0.6b") -> dict:
    """The edge columns on every row of RUN/gates.jsonl that has a render, then the engine's action (ENGINE_ACTION):
    `refuse` writes `nv_refuse` (and `gate: nv_edge` when no other gate fired); `warn` writes `nv_warn` and
    `nv_warn_sides` and refuses nothing. Either way a row's earlier edge refusal is lifted first, so gating a run
    again under another engine's action leaves no stale refusal; `refuse=False` writes the columns only."""
    if engine not in ENGINE_ACTION:
        raise ValueError(f"engine {engine!r}: the edge gate knows {sorted(ENGINE_ACTION)}")
    action = ENGINE_ACTION[engine] if refuse else None
    run = Path(run)
    rows = H.rows_of(run / "gates.jsonl")
    n = head_n = tail_n = refused = warned = newly = 0
    for r in rows:
        p = run / renders / f"{r['id']}.wav"
        if not p.exists():
            continue
        x, sr = read_audio(p)
        e = edges(tagger, x, sr, edge_s)
        hv, tv = e["head"], e["tail"]
        r["nv_head"] = sorted(set(hv["frame_tags"]) | set(hv["event_tags"]))
        r["nv_tail"] = sorted(set(tv["frame_tags"]) | set(tv["event_tags"]))
        r["nv_head_p"] = max(hv["p"].values(), default=0.0)
        r["nv_tail_p"] = max(tv["p"].values(), default=0.0)
        r["nv_profile"] = tagger.profile
        r["nv_engine"] = engine
        for k in ("nv_refuse", "nv_refuse_sides", "nv_warn", "nv_warn_sides"):
            r.pop(k, None)
        if r.get("gate") == "nv_edge":
            r["gate"] = None
        n += 1
        head_n += bool(r["nv_head"])
        tail_n += bool(r["nv_tail"])
        sides = refuse_sides(r["nv_head_p"], r["nv_tail_p"], head_p, tail_p)
        if action == "refuse":
            r["nv_refuse"], r["nv_refuse_sides"] = bool(sides), sides
            refused += bool(sides)
            if sides and not r.get("gate"):
                r["gate"] = "nv_edge"
                newly += 1
        elif action == "warn":
            r["nv_warn"], r["nv_warn_sides"] = bool(sides), sides
            warned += bool(sides)
    _sio.write_text_atomic(Path(out or run / "gates.jsonl"), "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
    res = {"measured": n, "head_tagged": head_n, "tail_tagged": tail_n, "refused": refused, "gate_changed": newly,
           "engine": engine}
    if action == "warn":
        res["warned"] = warned
    return {**res, "head_p": head_p, "tail_p": tail_p} if refuse else res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tag")
    t.add_argument("model", type=Path)
    t.add_argument("inputs", nargs="+", type=Path)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--edge", type=float, default=EDGE_S)
    t.add_argument("--profile", default="sensitive", choices=sorted(PROFILES))
    g = sub.add_parser("gate")
    g.add_argument("run", type=Path)
    g.add_argument("model", type=Path)
    g.add_argument("--renders", default="renders")
    g.add_argument("--edge", type=float, default=EDGE_S)
    g.add_argument("--profile", default="sensitive", choices=sorted(PROFILES))
    g.add_argument("--head-p", type=float, default=REFUSE_HEAD_P)
    g.add_argument("--tail-p", type=float, default=REFUSE_TAIL_P)
    g.add_argument("--engine", required=True, choices=sorted(ENGINE_ACTION),
                   help="the engine that rendered the run: 0.6b refuses over the thresholds, 1.7b only warns")
    g.add_argument("--no-refuse", action="store_true", help="the switch off: diagnostic columns only, no refusal")
    g.add_argument("--out", type=Path, help="write the rows here instead of RUN/gates.jsonl")
    k = sub.add_parser("calibrate")
    k.add_argument("--pos", type=Path, nargs="+", required=True)
    k.add_argument("--neg", type=Path, nargs="+", required=True)
    k.add_argument("--budget", type=float, default=FALSE_REFUSE_BUDGET)
    k.add_argument("--out", type=Path)
    c = sub.add_parser("clips")
    c.add_argument("model", type=Path)
    c.add_argument("inputs", nargs="+", type=Path)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--edge", type=float, default=CLIP_EDGE_S)
    c.add_argument("--profile", default="sensitive", choices=sorted(PROFILES))
    a = ap.parse_args(argv)
    try:
        return _run(a)
    except FileNotFoundError as err:
        print(f"events: {err}", file=sys.stderr)
        return 2


def _run(a: argparse.Namespace) -> int:
    if a.cmd == "calibrate":
        rep = calibrate([r for f in a.pos for r in H.rows_of(f)], [r for f in a.neg for r in H.rows_of(f)], a.budget)
        text = json.dumps(rep, indent=1, allow_nan=False)
        if a.out:
            _sio.write_text_atomic(a.out, text + "\n")
        print(text)
        return 0
    tagger = Tagger(a.model, a.profile)
    if a.cmd == "gate":
        print(json.dumps(gate_run(a.run, tagger, a.renders, a.edge, not a.no_refuse, a.head_p, a.tail_p, a.out,
                                  a.engine), allow_nan=False))
        return 0
    rows = tag_files(tagger, collect(a.inputs), a.edge)
    if a.cmd == "clips":
        rows = [{"id": r["id"], "file": r["file"], "dur_s": r["dur_s"], "edge_s": r["edge_s"], **clip_flags(r)}
                for r in rows]
        print(json.dumps({"clips": len(rows), "flagged": sum(r["flag"] for r in rows)}, allow_nan=False))
    else:
        print(json.dumps({"clips": len(rows), "head_tagged": sum(bool(r["head"]["frame_tags"]) for r in rows),
                          "tail_tagged": sum(bool(r["tail"]["frame_tags"]) for r in rows)}, allow_nan=False))
    _sio.write_text_atomic(a.out, "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
