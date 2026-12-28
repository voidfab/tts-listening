# Parts of this file are ported from transformers 4.48.2 and changed (torch to numpy; one clip at a time),
# https://github.com/huggingface/transformers at b673c16cad81c71f70903a9a63f5b5f06014aa9e, Apache-2.0:
#   hz_to_mel, mel_to_hz and mel_bank from audio_utils.py (Copyright 2023 The HuggingFace Inc. team and the librosa &
#   torchaudio authors; its filter bank is adapted from torchaudio, BSD-2-Clause, and librosa, ISC), log_mel from
#   models/whisper/feature_extraction_whisper.py (Copyright 2022 The HuggingFace Inc. team), and WhisperEncoder's layer
#   order from models/whisper/modeling_whisper.py (Copyright 2022 The OpenAI Authors and The HuggingFace Inc. team).
"""Whisper's encoder (large-v3 is the pinned checkpoint), ported to numpy with its log-mel front end: every hidden
state of a clip.

It follows transformers' `WhisperEncoder` and `WhisperFeatureExtractor` as of 4.48 (the header names the ported parts)
and is checked against both at random weights (tests/test_whisper_enc.py).

Front end: 16 kHz mono, zero-padded (or cut) to 30 s; a periodic Hann window of 400, hop 160, reflect-centered;
the power spectrum through a Slaney-normalized Slaney-scale mel bank (128 bins, 0 to 8 kHz); log10 floored at 1e-10;
the last frame dropped; clamped to (max - 8); (x + 4) / 4. Encoder: two convolutions (k 3, the second stride 2) with
GELU, the learned positions, pre-layer-norm blocks, a final layer norm. `hidden_states` follows transformers'
`output_hidden_states`: the block-0 input, each block's input after it, and the final normed output last.

Only the frames the audio covers are kept (ceil(samples / 320), at most 1,500): the padding's frames are not the
clip. numpy and scipy (erf) only; the decoder's weights are never read.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import encoders as E  # noqa: E402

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

N_FFT, HOP, CHUNK_S = 400, 160, 30
NODE_FRAMES = 10  # 20 ms encoder frames, 10 to a 200 ms node
SVQ_LAYERS = (8, 16, 24, 28, 32)  # SVQ-TR's layers of large-v3 (hidden_states indices)


def hz_to_mel(f: np.ndarray) -> np.ndarray:
    f = np.asarray(f, np.float64)
    lin = 3.0 * f / 200.0
    logstep = math.log(6.4) / 27.0
    return np.where(f >= 1000.0, 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / logstep, lin)


def mel_to_hz(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, np.float64)
    logstep = math.log(6.4) / 27.0
    return np.where(m >= 15.0, 1000.0 * np.exp(logstep * (m - 15.0)), 200.0 * m / 3.0)


def mel_bank(n_mels: int, sr: int = E.SR, n_fft: int = N_FFT, fmax: float = 8000.0) -> np.ndarray:
    """(n_fft // 2 + 1, n_mels): triangles on the Slaney mel scale, each scaled to unit area (Slaney norm)."""
    fft = np.linspace(0, sr / 2, n_fft // 2 + 1)
    pts = mel_to_hz(np.linspace(hz_to_mel(0.0), hz_to_mel(fmax), n_mels + 2))
    diff = np.diff(pts)
    slopes = pts[None, :] - fft[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    bank = np.maximum(0.0, np.minimum(down, up))
    return bank * (2.0 / (pts[2: n_mels + 2] - pts[:n_mels]))


def log_mel(x16: np.ndarray, n_mels: int) -> np.ndarray:
    """(n_mels, 3000) for one clip padded or cut to 30 s."""
    n = CHUNK_S * E.SR
    x = np.zeros(n, np.float64)
    a = np.asarray(x16, np.float64)[:n]
    x[: len(a)] = a
    xp = np.pad(x, N_FFT // 2, mode="reflect")
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)  # periodic Hann
    frames = np.lib.stride_tricks.sliding_window_view(xp, N_FFT)[::HOP] * win
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2  # (frames, bins)
    mel = (power @ mel_bank(n_mels)).T
    spec = np.log10(np.maximum(mel, 1e-10))[:, :-1]
    spec = np.maximum(spec, spec.max() - 8.0)
    return ((spec + 4.0) / 4.0).astype(np.float32)


def valid_frames(samples: int) -> int:
    return max(1, min(CHUNK_S * E.SR // (2 * HOP), -(-samples // (2 * HOP))))


class WhisperEncoder:
    def __init__(self, cfg: dict, weights: dict[str, np.ndarray], prefix: str = "model.encoder."):
        if cfg.get("model_type") != "whisper":
            raise ValueError(f"model_type {cfg.get('model_type')!r} is not whisper")
        self.cfg, self.pre = cfg, prefix
        self.heads = int(cfg["encoder_attention_heads"])
        self.layers = int(cfg["encoder_layers"])
        self.n_mels = int(cfg["num_mel_bins"])
        self._w: dict[str, np.ndarray] = {}
        self._src = weights
        if self.pre + "conv1.weight" not in weights:
            raise ValueError("the encoder's weights are missing")

    @classmethod
    def from_dir(cls, d: Path) -> WhisperEncoder:
        cfg = json.loads(_sio.read_text_safe(Path(d) / "config.json"), parse_constant=_sio.reject_nonfinite)
        return cls(cfg, E.read_safetensors(Path(d) / "model.safetensors"))

    def _g(self, name: str) -> np.ndarray:
        """One encoder tensor as float32, cast once (the memory map stays fp16 until a tensor is first used)."""
        if name not in self._w:
            self._w[name] = np.asarray(self._src[self.pre + name], np.float32)
        return self._w[name]

    def _conv(self, x: np.ndarray, n: str, stride: int) -> np.ndarray:
        return E.gelu(E.conv1d(np.pad(x, ((1, 1), (0, 0))), self._g(f"{n}.weight"), self._g(f"{n}.bias"), stride))

    def _attention(self, x: np.ndarray, p: str) -> np.ndarray:
        t, c = x.shape
        hd = c // self.heads
        q = (x @ self._g(p + "q_proj.weight").T + self._g(p + "q_proj.bias")) * np.float32(hd ** -0.5)
        k = x @ self._g(p + "k_proj.weight").T  # k_proj has no bias
        v = x @ self._g(p + "v_proj.weight").T + self._g(p + "v_proj.bias")
        q, k, v = (a.reshape(t, self.heads, hd).transpose(1, 0, 2) for a in (q, k, v))
        o = (E.softmax(q @ k.transpose(0, 2, 1)) @ v).transpose(1, 0, 2).reshape(t, c)
        return o @ self._g(p + "out_proj.weight").T + self._g(p + "out_proj.bias")

    def hidden_states(self, x16: np.ndarray) -> list[np.ndarray]:
        """Every hidden state (frames x d_model) over the full 30 s window, transformers' order."""
        h = self._conv(log_mel(x16, self.n_mels).T, "conv1", 1)
        h = self._conv(h, "conv2", 2)
        h = (h + self._g("embed_positions.weight")[: h.shape[0]]).astype(np.float32)
        eps = 1e-5
        states = []
        for i in range(self.layers):
            states.append(h)
            p = f"layers.{i}."
            a = E.layer_norm(h, self._g(p + "self_attn_layer_norm.weight"), self._g(p + "self_attn_layer_norm.bias"), eps)
            h = h + self._attention(a, p + "self_attn.")
            f = E.layer_norm(h, self._g(p + "final_layer_norm.weight"), self._g(p + "final_layer_norm.bias"), eps)
            f = E.gelu(f @ self._g(p + "fc1.weight").T + self._g(p + "fc1.bias"))
            h = (h + f @ self._g(p + "fc2.weight").T + self._g(p + "fc2.bias")).astype(np.float32)
        states.append(E.layer_norm(h, self._g("layer_norm.weight"), self._g("layer_norm.bias"), eps))
        return states

    def embed_layers(self, x16: np.ndarray, node_layers: tuple[int, ...] = SVQ_LAYERS) -> dict[str, np.ndarray]:
        """{"stats": (layers + 1, 2 x d) mean and std over the clip's own frames of every hidden state, "nodes":
        (len(node_layers), N, d) those layers averaged over 200 ms}. Matrices: private, never the cache."""
        x = np.asarray(x16, np.float32)
        t = valid_frames(len(x))
        states = [s[:t] for s in self.hidden_states(x)]
        if t < 2:  # stats_pool needs two frames for its n - 1 spread
            states = [np.concatenate([s, s]) for s in states]
        node_layers = tuple(i for i in node_layers if i < len(states)) or (len(states) - 1,)  # a small test model
        return {"stats": np.stack([E.stats_pool(s) for s in states]),
                "nodes": np.stack([E.window_mean(states[i], NODE_FRAMES) for i in node_layers])}
