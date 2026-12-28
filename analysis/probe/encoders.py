# Parts of this file are ported from other projects and changed (torch to numpy; one clip at a time):
#   transformers 4.48.2, https://github.com/huggingface/transformers at b673c16cad81c71f70903a9a63f5b5f06014aa9e,
#     Apache-2.0, Copyright 2021 The Fairseq Authors, Microsoft Research, and The HuggingFace Inc. team: relative_buckets
#     and the gated position bias in Encoder._attention from models/wavlm/modeling_wavlm.py, zero_mean_unit_var from
#     models/wav2vec2/feature_extraction_wav2vec2.py; the layer order follows the WavLM, Wav2Vec2 and HuBERT models.
#   torchaudio 2.6.0, https://github.com/pytorch/audio at d8831425203385077a03c1d92cfbbe3bf2106008, BSD-2-Clause,
#     Copyright (c) 2017 Facebook Inc. (Soumith Chintala), All rights reserved: resample_hann from
#     _get_sinc_resample_kernel and _apply_sinc_resample_kernel in src/torchaudio/functional/functional.py.
"""Published speech encoders, ported to numpy, plus the front end and a numbers-only embedding cache.

  tbr        Orange Speaker-wavLM-tbr: WavLM-large fine-tuned to keep timbre only (128-d, L2-normalized)
  pro        Orange Speaker-wavLM-pro: the same backbone fine-tuned to keep the non-timbral traits (250-d)
  audeering  audeering wav2vec2-large-robust-12-ft-emotion-msp-dim: arousal, dominance, valence (and the pooled layer)
  hubert     facebook/hubert-base-ls960, frozen: the mean-pooled last layer (768-d) and the last layer averaged over
             100 ms windows (AnimeScore's backbone)

The encoders are a numpy port that follows transformers' code (the header names the parts): `WavLMModel` and
`Wav2Vec2Model` with `do_stable_layer_norm`, and `HubertModel` with the group-normed front end and post-layer-norm
blocks, as of transformers 4.48.2. The pooling and the heads follow what the checkpoints' repositories describe; no code
is copied from those repositories. The checkpoints themselves are not redistributed: `probe_host.py fetch`
downloads them at the pinned revision and checks their sha256.

Why numpy and not torch or MLX: the environment these were written for had neither torch nor a WavLM port, and numpy was
already there. numpy float32 matmuls run on the CPU's matrix unit, which is fast enough for a few thousand
short clips. The port is checked against the reference at random weights (the torch parity test) and, for audeering,
against stored CUDA scores of the reference model on the same WAVs.

Front end: a WAV is read as mono and resampled to 16 kHz with a Hann-windowed sinc kernel (6 zero crossings, rolloff
0.99; the same math as torchaudio's default `resample`). Then, per model:

  Orange     the first 20 s; (x - mean) / std (n - 1, no epsilon); WavLM; mean and std (n - 1, floored at 1e-10
             before the root) over time of the last layer; affine 2048->512, ReLU, batch norm (running stats, eps 1e-3,
             no affine), affine ->dim, ReLU, batch norm; L2 normalize.
  audeering  the first 30 s; (x - mean) / sqrt(var + 1e-7); wav2vec2 (12 layers); mean over time of the last layer;
             dense, tanh, out_proj -> [arousal, dominance, valence].
  hubert     the first 30 s; (x - mean) / sqrt(var + 1e-7) (the checkpoint's `do_normalize`); HuBERT base (12 layers,
             post-layer-norm); the mean over time of the last layer, and its 50 Hz frames averaged 5 at a time.

numpy and scipy (erf) only.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import wave
from dataclasses import dataclass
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

SR = 16000
CACHE_SCHEMA = "voicetune-probe-cache/1"
MAX_CACHE_DIM = 4096  # an embedding is a short vector; one second of 16 kHz audio is 16,000 numbers


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo: str
    revision: str
    sha256: str  # model.safetensors
    config_sha256: str  # config.json
    size: int
    head: str  # "orange", "audeering" or "frames"
    max_s: float
    license: str
    dim: int


MODELS: dict[str, ModelSpec] = {
    "tbr": ModelSpec(
        "tbr", "Orange/Speaker-wavLM-tbr", "b8d2608d56f18e2b6e27ba566cf69132e2c2ad6c",
        "8583b130f32acae432dde0cd54d978c69521ac099ad9196d33df552ff893f497",
        "7c78e2802bbf2a2e418ee2e1cf40d7fe9d01c9fa8bd76b31cd07262126c3d40d", 1266337184, "orange", 20.0,
        "CC-BY-SA-3.0", 128,
    ),
    "pro": ModelSpec(
        "pro", "Orange/Speaker-wavLM-pro", "8451deb7b5019b9a99b1ed6a528dc75ba6b62b08",
        "ad40a04ae6f0b46dbe6c7a6db71ff46f99775c59a0dccf61eb91f29216fbb2d4",
        "45efcd03da616a7e16a1c41ab2e982eb281e770a2b9cafc1c525fdbd40b5e15f", 1266588504, "orange", 20.0,
        "CC-BY-SA-3.0", 250,
    ),
    "audeering": ModelSpec(
        "audeering", "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim", "6eba34a2485ea31cb03600241787c3a5edab8626",
        "efa5ac1a13b2d2f42182738e44794b1eb4c0cdd221a8b4ae11304c3a5f5fae95",
        "c0962c3d1f065972bbebbba0bbffb8016ef4e9aae4a9b07e5fec22f770d2cddb", 661375508, "audeering", 30.0,
        "CC-BY-NC-SA-4.0", 3,
    ),
    # main carries only pytorch_model.bin; refs/pr/2 is the hub's safetensors conversion of the same weights.
    "hubert": ModelSpec(
        "hubert", "facebook/hubert-base-ls960", "af46f65f540dc3ca7aa59f46c6c3d5dbb4374fa8",
        "ec18ca2453e7cf3de5e4fc5b79e7484b27506ed0ad684282ddd10ecb9492f37f",
        "56be398848bbd9cbc720172b0d45b2f01cac7652f2968f0f31f5faf9f2986acc", 377510580, "frames", 30.0,
        "Apache-2.0", 768,
    ),
    # The encoder only (whisper_enc.py); the decoder's tensors in the same file are never read.
    "whisper": ModelSpec(
        "whisper", "openai/whisper-large-v3", "06f233fe06e710322aca913c1bc4249a0d71fce1",
        "a8e94b85976e5864ba3e9525c7e6c83b2a1eca42d4b797a0c7c24d778e40fd95",
        "ad0e8d1e46f4d01f7861a21509e5d0f977d6cc1f367a370603c92541d819807b", 3087130976, "whisper", 30.0,
        "Apache-2.0", 1280,
    ),
}
FRAME_POOL = 5  # 50 Hz HuBERT frames averaged 5 at a time: one row per 100 ms
NODE_POOL = 10  # ... and 10 at a time: one SVQ-TR node per 200 ms


# ---------------------------------------------------------------- safetensors (read and, for tests, write)

_ST_DTYPES = {"F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32, "F64": np.float64}


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    """Every tensor of a .safetensors file as a read-only numpy view over a memory map (nothing is copied)."""
    return read_safetensors_bytes(np.memmap(path, dtype=np.uint8, mode="r"))


def read_safetensors_bytes(raw) -> dict[str, np.ndarray]:
    """read_safetensors over a bytes-like buffer already in memory (views, nothing copied)."""
    raw = np.frombuffer(raw, dtype=np.uint8)
    n = struct.unpack("<Q", raw[:8].tobytes())[0]
    header = json.loads(raw[8: 8 + n].tobytes(), parse_constant=_sio.reject_nonfinite)
    base = 8 + n
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        dt = np.dtype(_ST_DTYPES[info["dtype"]]).newbyteorder("<")
        out[name] = np.frombuffer(raw, dtype=dt, count=(b - a) // dt.itemsize, offset=base + a).reshape(tuple(info["shape"]))
    return out


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    inv = {np.dtype(v): k for k, v in _ST_DTYPES.items()}
    header, blobs, off = {}, [], 0
    for name, arr in tensors.items():
        a = np.asarray(arr)
        a = a if a.flags.c_contiguous else a.copy(order="C")  # keeps a 0-d scalar 0-d
        b = a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()
        header[name] = {"dtype": inv[a.dtype], "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header, allow_nan=False).encode()
    h += b" " * (-len(h) % 8)
    _sio.write_bytes_atomic(Path(path), struct.pack("<Q", len(h)) + h + b"".join(blobs))


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with _sio.open_read_safe(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


# ---------------------------------------------------------------- the front end


def resample_hann(x: np.ndarray, orig: int, new: int, width_zc: int = 6, rolloff: float = 0.99) -> np.ndarray:
    """Band-limited resampling with a Hann-windowed sinc (torchaudio's default kernel), one channel."""
    x = np.asarray(x, dtype=np.float32)
    if orig == new:
        return x.copy()
    g = math.gcd(orig, new)
    o, n = orig // g, new // g
    base = min(o, n) * rolloff
    width = math.ceil(width_zc * o / base)
    idx = np.arange(-width, width + o, dtype=np.float64)[None, :] / o
    t = (np.arange(0, -n, -1, dtype=np.float64)[:, None] / n + idx) * base
    t = np.clip(t, -width_zc, width_zc)
    window = np.cos(t * math.pi / width_zc / 2) ** 2
    t = t * math.pi
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(t == 0, 1.0, np.sin(t) / t)
    kernel = (k * window * (base / o)).astype(np.float32)  # (n, K)
    padded = np.pad(x, (width, width + o))
    frames = np.lib.stride_tricks.sliding_window_view(padded, kernel.shape[1])[::o]
    out = (frames @ kernel.T).reshape(-1)
    return np.ascontiguousarray(out[: math.ceil(n * len(x) / o)], dtype=np.float32)


def read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    with _sio.open_read_safe(path, "rb") as _fh, wave.open(_fh, "rb") as w:
        sr, ch, width, frames = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(frames)
    if width != 2:
        raise ValueError(f"{Path(path).name}: only 16-bit PCM is read here")
    x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    return x.reshape(-1, ch).mean(axis=1), sr


def load16(path: Path) -> np.ndarray:
    x, sr = read_wav_mono(path)
    return resample_hann(x, sr, SR)


def truncate(x: np.ndarray, max_s: float) -> np.ndarray:
    return x[: int(round(max_s * SR))]


def mvn_unbiased(x: np.ndarray) -> np.ndarray:
    """Orange's input normalization: (x - mean) / std with torch's default std (n - 1), no epsilon."""
    x = np.asarray(x, dtype=np.float32)
    return ((x - x.mean()) / x.std(ddof=1)).astype(np.float32)


def zero_mean_unit_var(x: np.ndarray) -> np.ndarray:
    """audeering's feature extractor (`do_normalize`): (x - mean) / sqrt(population var + 1e-7)."""
    x = np.asarray(x, dtype=np.float32)
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype(np.float32)


# ---------------------------------------------------------------- the network's pieces (time-major: rows are frames)


def erf_numpy(x: np.ndarray) -> np.ndarray:
    """Abramowitz and Stegun 7.1.26 (absolute error under 1.5e-7): the fallback on a host without scipy."""
    s = np.sign(x)
    a = np.abs(x).astype(np.float64)
    t = 1.0 / (1.0 + 0.3275911 * a)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return (s * (1.0 - poly * np.exp(-a * a))).astype(np.float32)


def gelu(x: np.ndarray) -> np.ndarray:
    try:
        from scipy.special import erf
    except ImportError:  # an environment without scipy
        erf = erf_numpy

    return (0.5 * x * (1.0 + erf(x / np.float32(math.sqrt(2.0))))).astype(np.float32)


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    m = x.mean(axis=-1, keepdims=True)
    v = ((x - m) ** 2).mean(axis=-1, keepdims=True)
    return ((x - m) / np.sqrt(v + eps) * w + b).astype(np.float32)


def conv1d(x: np.ndarray, w: np.ndarray, b: np.ndarray | None, stride: int) -> np.ndarray:
    """x (L, Cin), w (Cout, Cin, K), no padding -> (L_out, Cout): one matmul per kernel tap, no im2col copy."""
    k = w.shape[2]
    n = (x.shape[0] - k) // stride + 1
    out = np.zeros((n, w.shape[0]), np.float32)
    for j in range(k):
        out += x[j: j + stride * (n - 1) + 1: stride] @ w[:, :, j].T
    if b is not None:
        out += b
    return out


def weight_norm(g: np.ndarray, v: np.ndarray) -> np.ndarray:
    """torch's weight_norm with dim=2: w = g * v / ||v||, the norm taken over every dim but the kernel's."""
    norm = np.sqrt((v.astype(np.float64) ** 2).sum(axis=(0, 1), keepdims=True))
    return (g * (v / norm)).astype(np.float32)


def pos_conv(x: np.ndarray, w: np.ndarray, b: np.ndarray, groups: int) -> np.ndarray:
    """The positional convolution: grouped, padded by K // 2 on both sides, the extra frame of an even kernel dropped,
    then GELU. x (T, C), w (C, C / groups, K)."""
    t, c = x.shape
    k = w.shape[2]
    per = c // groups
    xp = np.pad(x, ((k // 2, k // 2), (0, 0)))
    out = np.empty((t, c), np.float32)
    for gi in range(groups):
        sl = slice(gi * per, (gi + 1) * per)
        win = np.lib.stride_tricks.sliding_window_view(xp[:, sl], k, axis=0)[:t]  # (t, per_in, K)
        out[:, sl] = win.reshape(t, per * k) @ w[sl].reshape(per, per * k).T
    return gelu(out + b)


def relative_buckets(rel: np.ndarray, num_buckets: int, max_distance: int) -> np.ndarray:
    """WavLM's bucketed relative positions (bidirectional): exact below a quarter of the buckets, log-spaced above."""
    half = num_buckets // 2
    rel = np.asarray(rel, dtype=np.int64)
    out = (rel > 0).astype(np.int64) * half
    a = np.abs(rel)
    max_exact = half // 2
    with np.errstate(divide="ignore"):
        large = max_exact + (np.log(a.astype(np.float32) / max_exact) / math.log(max_distance / max_exact)
                             * (half - max_exact)).astype(np.float32)
    large = np.minimum(np.where(np.isfinite(large), large, 0).astype(np.int64), half - 1)
    return out + np.where(a < max_exact, a, large)


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def group_norm_per_channel(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """GroupNorm with one group per channel (HuBERT's first conv layer): each channel normalized over time."""
    m = x.mean(axis=0, keepdims=True)
    v = ((x - m) ** 2).mean(axis=0, keepdims=True)
    return ((x - m) / np.sqrt(v + eps) * w + b).astype(np.float32)


def window_mean(h: np.ndarray, k: int) -> np.ndarray:
    """Rows averaged k at a time (a last partial window kept)."""
    n = -(-h.shape[0] // k)
    return np.stack([h[i * k: (i + 1) * k].mean(axis=0) for i in range(n)]).astype(np.float32)


def stats_pool(h: np.ndarray) -> np.ndarray:
    """Mean and standard deviation over time (n - 1; the variance floored at 1e-10 before the root)."""
    v = np.maximum(h.var(axis=0, ddof=1), 1e-10)
    return np.concatenate([h.mean(axis=0), np.sqrt(v)]).astype(np.float32)


def mean_pool(h: np.ndarray) -> np.ndarray:
    return h.mean(axis=0).astype(np.float32)


# ---------------------------------------------------------------- the encoder


class Encoder:
    """WavLM or wav2vec2 (stable layer norm, layer-normed conv front end) with the Orange or the audeering head, or
    HuBERT (group-normed conv front end, post-layer-norm blocks) with the frames head."""

    def __init__(self, cfg: dict, weights: dict[str, np.ndarray], head: str, max_s: float):
        if cfg.get("model_type") not in ("wavlm", "wav2vec2", "hubert"):
            raise ValueError(f"model_type {cfg.get('model_type')!r} is not ported")
        self.hubert = cfg["model_type"] == "hubert"
        if self.hubert:
            if cfg.get("feat_extract_norm") != "group" or cfg.get("do_stable_layer_norm"):
                raise ValueError("HuBERT is ported with the group-normed front end and post-layer-norm blocks only")
        elif cfg.get("feat_extract_norm") != "layer" or not cfg.get("do_stable_layer_norm"):
            raise ValueError("only the layer-normed front end with stable layer norm is ported")
        if head not in (("frames",) if self.hubert else ("orange", "audeering")):
            raise ValueError(f"head {head!r}")
        self.cfg, self.w, self.head, self.max_s = cfg, weights, head, max_s
        self.pre = {"wavlm": "wavlm.", "wav2vec2": "wav2vec2.", "hubert": ""}[cfg["model_type"]]
        self.wavlm = cfg["model_type"] == "wavlm"
        self.eps = float(cfg.get("layer_norm_eps", 1e-5))
        self.heads = int(cfg["num_attention_heads"])
        p = self.pre + "encoder.pos_conv_embed.conv."
        g = weights.get(p + "parametrizations.weight.original0", weights.get(p + "weight_g"))
        v = weights.get(p + "parametrizations.weight.original1", weights.get(p + "weight_v"))
        if g is None or v is None:
            raise ValueError("the positional convolution's weight-norm parameters are missing")
        self.pos_w = weight_norm(np.asarray(g, np.float32), np.asarray(v, np.float32))
        need = [self.pre + "encoder.layer_norm.weight"]
        need += {"orange": ["top_layers.affine1.weight"], "audeering": ["classifier.out_proj.weight"],
                 "frames": [self.pre + "feature_projection.layer_norm.weight"]}[head]
        missing = [k for k in need if k not in weights]
        if missing:
            raise ValueError(f"missing weights: {missing}")
        self._bias_cache: dict[int, np.ndarray] = {}

    @classmethod
    def from_dir(cls, d: Path, spec: ModelSpec) -> Encoder:
        cfg = json.loads(_sio.read_text_safe(Path(d) / "config.json"), parse_constant=_sio.reject_nonfinite)
        if spec.head == "audeering":
            labels = [(cfg.get("id2label") or {}).get(str(i)) for i in range(3)]
            if labels != ["arousal", "dominance", "valence"]:
                raise ValueError(f"audeering's label order is {labels}, not arousal, dominance, valence")
            cfg["num_labels"] = 3
        return cls(cfg, read_safetensors(Path(d) / "model.safetensors"), spec.head, spec.max_s)

    def _g(self, name: str) -> np.ndarray:
        return self.w[self.pre + name]

    def features(self, x16: np.ndarray) -> np.ndarray:
        h = x16.astype(np.float32)[:, None]
        cfg = self.cfg
        for i, (k, s) in enumerate(zip(cfg["conv_kernel"], cfg["conv_stride"])):
            p = f"feature_extractor.conv_layers.{i}."
            b = self.w.get(self.pre + p + "conv.bias")
            h = conv1d(h, self._g(p + "conv.weight"), b, s)
            if self.hubert:  # the group norm sits on the first layer only
                if i == 0:
                    h = group_norm_per_channel(h, self._g(p + "layer_norm.weight"), self._g(p + "layer_norm.bias"))
                h = gelu(h)
            else:
                h = gelu(layer_norm(h, self._g(p + "layer_norm.weight"), self._g(p + "layer_norm.bias"), 1e-5))
            assert h.shape[1] == cfg["conv_dim"][i] and k == self._g(p + "conv.weight").shape[2]
        return h

    def _position_bias(self, t: int) -> np.ndarray:
        if t not in self._bias_cache:
            pos = np.arange(t)
            buckets = relative_buckets(pos[None, :] - pos[:, None], int(self.cfg["num_buckets"]),
                                       int(self.cfg["max_bucket_distance"]))
            table = self._g("encoder.layers.0.attention.rel_attn_embed.weight")  # (buckets, heads)
            self._bias_cache = {t: np.ascontiguousarray(table[buckets].transpose(2, 0, 1), np.float32)}
        return self._bias_cache[t]

    def _attention(self, x: np.ndarray, i: int, bias: np.ndarray | None) -> np.ndarray:
        p = f"encoder.layers.{i}.attention."
        t, c = x.shape
        hd = c // self.heads

        def proj(n):
            return x @ self._g(p + f"{n}.weight").T + self._g(p + f"{n}.bias")

        q = proj("q_proj").reshape(t, self.heads, hd).transpose(1, 0, 2) * np.float32(hd ** -0.5)
        k = proj("k_proj").reshape(t, self.heads, hd).transpose(1, 0, 2)
        v = proj("v_proj").reshape(t, self.heads, hd).transpose(1, 0, 2)
        scores = q @ k.transpose(0, 2, 1)  # (heads, t, t)
        if bias is not None:
            xh = x.reshape(t, self.heads, hd).transpose(1, 0, 2)  # the gate reads the layer-normed input
            r = xh @ self._g(p + "gru_rel_pos_linear.weight").T + self._g(p + "gru_rel_pos_linear.bias")
            r = r.reshape(self.heads, t, 2, 4).sum(-1)
            gate = 1.0 / (1.0 + np.exp(-r))
            ga, gb = gate[..., :1], gate[..., 1:]
            const = self._g(p + "gru_rel_pos_const").reshape(self.heads, 1, 1)
            scores = scores + (ga * (gb * const - 1.0) + 2.0) * bias
        o = (softmax(scores) @ v).transpose(1, 0, 2).reshape(t, c)
        return o @ self._g(p + "out_proj.weight").T + self._g(p + "out_proj.bias")

    def _projected(self, x16: np.ndarray) -> np.ndarray:
        """The conv front end, the feature projection and the positional convolution: the encoder's input."""
        h = self.features(x16)
        h = layer_norm(h, self._g("feature_projection.layer_norm.weight"),
                       self._g("feature_projection.layer_norm.bias"), self.eps)
        h = h @ self._g("feature_projection.projection.weight").T + self._g("feature_projection.projection.bias")
        return h + pos_conv(h, self.pos_w, self._g("encoder.pos_conv_embed.conv.bias"),
                            int(self.cfg["num_conv_pos_embedding_groups"]))

    def hidden(self, x16: np.ndarray) -> np.ndarray:
        """The last hidden state (frames x hidden) of an already normalized 16 kHz input."""
        h = self._projected(x16)
        if self.hubert:
            return self._post_ln_blocks(h)
        bias = self._position_bias(h.shape[0]) if self.wavlm else None
        for i in range(int(self.cfg["num_hidden_layers"])):
            p = f"encoder.layers.{i}."
            a = layer_norm(h, self._g(p + "layer_norm.weight"), self._g(p + "layer_norm.bias"), self.eps)
            h = h + self._attention(a, i, bias)
            f = layer_norm(h, self._g(p + "final_layer_norm.weight"), self._g(p + "final_layer_norm.bias"), self.eps)
            f = gelu(f @ self._g(p + "feed_forward.intermediate_dense.weight").T
                     + self._g(p + "feed_forward.intermediate_dense.bias"))
            h = h + f @ self._g(p + "feed_forward.output_dense.weight").T + self._g(p + "feed_forward.output_dense.bias")
        return layer_norm(h, self._g("encoder.layer_norm.weight"), self._g("encoder.layer_norm.bias"), self.eps)

    def hidden_states(self, x16: np.ndarray) -> list[np.ndarray]:
        """HuBERT only: every hidden state of an already normalized 16 kHz input, in transformers' order
        (`output_hidden_states`): the normed input to block 0, then each block's output; the last is `hidden`."""
        if not self.hubert:
            raise ValueError("hidden_states is ported for HuBERT only")
        states: list[np.ndarray] = []
        self._post_ln_blocks(self._projected(x16), states)
        return states

    def embed_layers(self, x16: np.ndarray) -> dict[str, np.ndarray]:
        """HuBERT only: one clip -> {"stats": (layers + 1, 2 x hidden) mean and std over time of every hidden state,
        "nodes": (layers + 1, N, hidden) each state averaged over 200 ms}. Matrices: private, never the cache."""
        x = truncate(np.asarray(x16, dtype=np.float32), self.max_s)
        states = self.hidden_states(zero_mean_unit_var(x))
        return {"stats": np.stack([stats_pool(h) for h in states]),
                "nodes": np.stack([window_mean(h, NODE_POOL) for h in states])}

    def _post_ln_blocks(self, h: np.ndarray, states: list[np.ndarray] | None = None) -> np.ndarray:
        """HuBERT's encoder without stable layer norm: the encoder norm first, then attention -> add -> norm ->
        feed-forward -> add -> norm in each block. `states`, when given, collects every hidden state."""
        h = layer_norm(h, self._g("encoder.layer_norm.weight"), self._g("encoder.layer_norm.bias"), self.eps)
        if states is not None:
            states.append(h)
        for i in range(int(self.cfg["num_hidden_layers"])):
            p = f"encoder.layers.{i}."
            h = h + self._attention(h, i, None)
            h = layer_norm(h, self._g(p + "layer_norm.weight"), self._g(p + "layer_norm.bias"), self.eps)
            f = gelu(h @ self._g(p + "feed_forward.intermediate_dense.weight").T
                     + self._g(p + "feed_forward.intermediate_dense.bias"))
            h = h + f @ self._g(p + "feed_forward.output_dense.weight").T + self._g(p + "feed_forward.output_dense.bias")
            h = layer_norm(h, self._g(p + "final_layer_norm.weight"), self._g(p + "final_layer_norm.bias"), self.eps)
            if states is not None:
                states.append(h)
        return h

    def _orange_top(self, pooled: np.ndarray) -> np.ndarray:
        x = pooled
        for n in (1, 2):
            w = self.w[f"top_layers.affine{n}.weight"][:, :, 0]
            x = np.maximum(x @ w.T + self.w[f"top_layers.affine{n}.bias"], 0.0)
            x = (x - self.w[f"top_layers.batchnorm{n}.running_mean"]) / np.sqrt(
                self.w[f"top_layers.batchnorm{n}.running_var"] + 1e-3)
        return (x / max(float(np.linalg.norm(x)), 1e-12)).astype(np.float32)

    def embed(self, x16: np.ndarray) -> dict[str, np.ndarray]:
        """One 16 kHz mono clip -> {"emb": the L2 embedding} (Orange), {"avd", "pooled"} (audeering) or
        {"pooled", "frames"} (HuBERT; frames is a matrix and never goes into the numbers-only cache)."""
        x = truncate(np.asarray(x16, dtype=np.float32), self.max_s)
        if self.head == "frames":
            h = self.hidden(zero_mean_unit_var(x))
            return {"pooled": mean_pool(h), "frames": window_mean(h, FRAME_POOL)}
        if self.head == "orange":
            return {"emb": self._orange_top(stats_pool(self.hidden(mvn_unbiased(x))))}
        pooled = mean_pool(self.hidden(zero_mean_unit_var(x)))
        y = np.tanh(pooled @ self.w["classifier.dense.weight"].T + self.w["classifier.dense.bias"])
        avd = y @ self.w["classifier.out_proj.weight"].T + self.w["classifier.out_proj.bias"]
        return {"avd": avd.astype(np.float32), "pooled": pooled}


# ---------------------------------------------------------------- the numbers-only cache


def _check_key(key: str) -> None:
    if not key or key.startswith("/") or "\\" in key or ".." in Path(key).parts:
        raise ValueError("a cache key is a relative clip name or path, without '..'")


def save_cache(path: Path, vectors: dict[str, np.ndarray], meta: dict) -> None:
    """Short finite float vectors under relative keys, as .npz, and `<path>.json` with the meta. Anything shaped like
    audio (longer than MAX_CACHE_DIM), a matrix, a NaN or an absolute key is refused: the cache holds numbers only."""
    out = {}
    dims = set()
    for k, v in vectors.items():
        _check_key(k)
        a = np.asarray(v, dtype=np.float32)
        if a.ndim != 1 or not 0 < a.size <= MAX_CACHE_DIM:
            raise ValueError(f"cache value for one key has shape {a.shape}: a short 1-D vector is required")
        if not np.all(np.isfinite(a)):
            raise ValueError("a cache value is not finite")
        out[k] = a
        dims.add(a.size)
    path = Path(path)
    with _sio.open_write_atomic(path, "wb") as _fh:
        np.savez(_fh, **out)
    meta = {**meta, "schema": CACHE_SCHEMA, "n": len(out), "dim": dims.pop() if len(dims) == 1 else sorted(dims)}
    _sio.write_text_atomic(Path(f"{path}.json"), json.dumps(meta, indent=1, sort_keys=True, allow_nan=False))


def load_cache(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    path = Path(path)
    with _sio.open_read_safe(path, "rb") as _fh, np.load(_fh, allow_pickle=False) as z:
        vecs = {k: z[k] for k in z.files}
    meta = json.loads(_sio.read_text_safe(Path(f"{path}.json")), parse_constant=_sio.reject_nonfinite) if Path(f"{path}.json").exists() else {}
    return vecs, meta
