"""The numpy encoders on synthetic signals and random weights: no checkpoint, no voice audio."""

from __future__ import annotations

import json
import math
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import encoders as E  # noqa: E402


def _tone(f: float, sr: int, s: float = 1.0, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(sr * s)) / sr
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def _peak_hz(x: np.ndarray, sr: int) -> float:
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.argmax(spec) * sr / len(x))


# ---------------------------------------------------------------- the front end


def test_resample_24k_to_16k_keeps_a_passband_tone_and_its_level():
    x = _tone(440.0, 24000, 1.0)
    y = E.resample_hann(x, 24000, 16000)
    assert len(y) == 16000
    assert abs(_peak_hz(y, 16000) - 440.0) < 2.0
    mid = slice(2000, 14000)
    assert abs(np.sqrt(np.mean(y[mid] ** 2)) - 0.5 / math.sqrt(2)) < 0.01


def test_resample_removes_what_lies_above_the_new_nyquist():
    x = _tone(10000.0, 24000, 1.0)  # above 8 kHz: must not fold back into the 16 kHz copy
    y = E.resample_hann(x, 24000, 16000)
    assert np.sqrt(np.mean(y[2000:14000] ** 2)) < 0.01 * 0.5


def test_resample_length_rounds_up_and_identity_is_a_copy():
    assert len(E.resample_hann(np.zeros(1001, np.float32), 24000, 16000)) == math.ceil(1001 * 2 / 3)
    x = _tone(300.0, 16000, 0.1)
    np.testing.assert_array_equal(E.resample_hann(x, 16000, 16000), x)


def test_load16_reads_stereo_int16_at_24k_as_mono_16k(tmp_path):
    x = _tone(220.0, 24000, 0.5)
    stereo = np.stack([x, x], axis=1)
    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes((stereo * 32767).astype("<i2").tobytes())
    y = E.load16(p)
    assert y.dtype == np.float32 and y.ndim == 1 and len(y) == 8000
    assert abs(_peak_hz(y, 16000) - 220.0) < 3.0


def test_the_two_input_normalizations():
    x = np.array([1.0, 2.0, 3.0, 4.0], np.float32)
    m = E.mvn_unbiased(x)  # Orange: torch's std (n - 1), no epsilon
    assert abs(m.mean()) < 1e-6 and abs(m.std(ddof=1) - 1.0) < 1e-6
    z = E.zero_mean_unit_var(x)  # audeering's feature extractor: population variance + 1e-7
    np.testing.assert_allclose(z, (x - 2.5) / np.sqrt(1.25 + 1e-7), rtol=1e-6)


def test_truncation_is_by_seconds_at_16k():
    x = np.ones(16000 * 3, np.float32)
    assert len(E.truncate(x, 2.0)) == 32000
    assert len(E.truncate(x, 30.0)) == 48000


# ---------------------------------------------------------------- pooling and the pieces of the network


def test_stats_pooling_is_mean_then_unbiased_std_clamped():
    h = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]], np.float32)  # T=3, C=2
    p = E.stats_pool(h)
    np.testing.assert_allclose(p, [3.0, 5.0, 2.0, math.sqrt(1e-10)], rtol=1e-5)


def test_mean_pooling():
    h = np.arange(12, dtype=np.float32).reshape(4, 3)
    np.testing.assert_allclose(E.mean_pool(h), h.mean(axis=0))


def test_relative_position_buckets_at_the_wavlm_large_settings():
    rel = np.array([0, 1, -1, 79, -79, 80, -800, 799, 10000])
    got = E.relative_buckets(rel, num_buckets=320, max_distance=800)
    assert got.tolist() == [0, 161, 1, 239, 79, 240, 159, 160 + 159, 319]


def test_weight_norm_over_every_dim_but_the_kernel():
    rng = np.random.default_rng(1)
    v = rng.standard_normal((6, 2, 4)).astype(np.float32)
    g = rng.standard_normal((1, 1, 4)).astype(np.float32)
    w = E.weight_norm(g, v)
    for k in range(4):
        np.testing.assert_allclose(np.linalg.norm(w[:, :, k]), abs(g[0, 0, k]), rtol=1e-5)


def _conv_naive(x, w, b, stride):  # x (L, Cin), w (Cout, Cin, K)
    cout, cin, k = w.shape
    n = (len(x) - k) // stride + 1
    out = np.zeros((n, cout), np.float64)
    for t in range(n):
        seg = x[t * stride: t * stride + k]  # (K, Cin)
        out[t] = np.einsum("kc,ock->o", seg, w)
    return out + (0 if b is None else b)


def test_conv1d_time_major_matches_a_naive_loop():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((37, 5)).astype(np.float32)
    w = rng.standard_normal((4, 5, 3)).astype(np.float32)
    b = rng.standard_normal(4).astype(np.float32)
    np.testing.assert_allclose(E.conv1d(x, w, b, stride=2), _conv_naive(x, w, b, 2), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(E.conv1d(x, w, None, stride=1), _conv_naive(x, w, None, 1), rtol=1e-4, atol=1e-4)


def test_grouped_positional_conv_matches_a_naive_loop():
    rng = np.random.default_rng(3)
    t, c, groups, k = 9, 8, 2, 4
    x = rng.standard_normal((t, c)).astype(np.float32)
    w = rng.standard_normal((c, c // groups, k)).astype(np.float32)
    b = rng.standard_normal(c).astype(np.float32)
    got = E.pos_conv(x, w, b, groups)
    xp = np.pad(x, ((k // 2, k // 2), (0, 0)))
    ref = np.zeros((t + 1, c))
    per = c // groups
    for gi in range(groups):
        sl = slice(gi * per, (gi + 1) * per)
        ref[:, sl] = _conv_naive(xp[:, sl], w[sl], b[sl], 1)
    ref = ref[:t]  # the even kernel's extra frame is dropped
    ref = ref * 0.5 * (1 + np.vectorize(math.erf)(ref / math.sqrt(2)))
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------- tiny random models, end to end


def tiny_config(model_type: str) -> dict:
    return {
        "model_type": model_type, "conv_dim": [8, 8], "conv_kernel": [10, 3], "conv_stride": [5, 2],
        "conv_bias": model_type == "wav2vec2", "feat_extract_norm": "layer", "do_stable_layer_norm": True,
        "hidden_size": 16, "num_attention_heads": 2, "intermediate_size": 32, "num_hidden_layers": 2,
        "num_conv_pos_embeddings": 4, "num_conv_pos_embedding_groups": 2, "layer_norm_eps": 1e-5,
        "num_buckets": 32, "max_bucket_distance": 64, "embd_size": 6, "top_interm_size": 10, "num_labels": 3,
    }


def tiny_weights(cfg: dict, head: str, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    def r(*shape, s=0.2):
        return (rng.standard_normal(shape) * s).astype(np.float32)

    pre = "wavlm." if cfg["model_type"] == "wavlm" else "wav2vec2."
    h, inter = cfg["hidden_size"], cfg["intermediate_size"]
    w: dict[str, np.ndarray] = {}
    cin = 1
    for i, (c, k) in enumerate(zip(cfg["conv_dim"], cfg["conv_kernel"])):
        w[f"{pre}feature_extractor.conv_layers.{i}.conv.weight"] = r(c, cin, k)
        if cfg["conv_bias"]:
            w[f"{pre}feature_extractor.conv_layers.{i}.conv.bias"] = r(c)
        w[f"{pre}feature_extractor.conv_layers.{i}.layer_norm.weight"] = 1 + r(c)
        w[f"{pre}feature_extractor.conv_layers.{i}.layer_norm.bias"] = r(c)
        cin = c
    w[f"{pre}feature_projection.layer_norm.weight"] = 1 + r(cin)
    w[f"{pre}feature_projection.layer_norm.bias"] = r(cin)
    w[f"{pre}feature_projection.projection.weight"] = r(h, cin)
    w[f"{pre}feature_projection.projection.bias"] = r(h)
    kk, g = cfg["num_conv_pos_embeddings"], cfg["num_conv_pos_embedding_groups"]
    w[f"{pre}encoder.pos_conv_embed.conv.parametrizations.weight.original0"] = 1 + r(1, 1, kk)
    w[f"{pre}encoder.pos_conv_embed.conv.parametrizations.weight.original1"] = r(h, h // g, kk)
    w[f"{pre}encoder.pos_conv_embed.conv.bias"] = r(h)
    for i in range(cfg["num_hidden_layers"]):
        p = f"{pre}encoder.layers.{i}."
        for n in ("q_proj", "k_proj", "v_proj", "out_proj"):
            w[p + f"attention.{n}.weight"] = r(h, h)
            w[p + f"attention.{n}.bias"] = r(h)
        if cfg["model_type"] == "wavlm":
            w[p + "attention.gru_rel_pos_const"] = 1 + r(1, cfg["num_attention_heads"], 1, 1)
            w[p + "attention.gru_rel_pos_linear.weight"] = r(8, h // cfg["num_attention_heads"])
            w[p + "attention.gru_rel_pos_linear.bias"] = r(8)
            if i == 0:
                w[p + "attention.rel_attn_embed.weight"] = r(cfg["num_buckets"], cfg["num_attention_heads"])
        w[p + "layer_norm.weight"] = 1 + r(h)
        w[p + "layer_norm.bias"] = r(h)
        w[p + "final_layer_norm.weight"] = 1 + r(h)
        w[p + "final_layer_norm.bias"] = r(h)
        w[p + "feed_forward.intermediate_dense.weight"] = r(inter, h)
        w[p + "feed_forward.intermediate_dense.bias"] = r(inter)
        w[p + "feed_forward.output_dense.weight"] = r(h, inter)
        w[p + "feed_forward.output_dense.bias"] = r(h)
    w[f"{pre}encoder.layer_norm.weight"] = 1 + r(h)
    w[f"{pre}encoder.layer_norm.bias"] = r(h)
    if head == "orange":
        m, e = cfg["top_interm_size"], cfg["embd_size"]
        w["top_layers.affine1.weight"] = r(m, 2 * h, 1)
        w["top_layers.affine1.bias"] = r(m)
        w["top_layers.batchnorm1.running_mean"] = r(m)
        w["top_layers.batchnorm1.running_var"] = (1 + np.abs(r(m))).astype(np.float32)
        w["top_layers.affine2.weight"] = r(e, m, 1)
        w["top_layers.affine2.bias"] = r(e)
        w["top_layers.batchnorm2.running_mean"] = r(e)
        w["top_layers.batchnorm2.running_var"] = (1 + np.abs(r(e))).astype(np.float32)
    else:
        w["classifier.dense.weight"] = r(h, h)
        w["classifier.dense.bias"] = r(h)
        w["classifier.out_proj.weight"] = r(cfg["num_labels"], h)
        w["classifier.out_proj.bias"] = r(cfg["num_labels"])
    return w


def test_safetensors_round_trip_keeps_names_shapes_dtypes(tmp_path):
    w = {"a.weight": np.arange(6, dtype=np.float32).reshape(2, 3), "n": np.array(7, dtype=np.int64)}
    E.write_safetensors(tmp_path / "m.safetensors", w)
    got = E.read_safetensors(tmp_path / "m.safetensors")
    np.testing.assert_array_equal(got["a.weight"], w["a.weight"])
    assert got["n"].dtype == np.int64 and int(got["n"]) == 7


def test_a_tiny_orange_model_gives_a_unit_vector_and_honors_its_cap():
    cfg = tiny_config("wavlm")
    enc = E.Encoder(cfg, tiny_weights(cfg, "orange"), head="orange", max_s=0.25)
    x = np.random.default_rng(5).standard_normal(4000).astype(np.float32) * 0.1
    out = enc.embed(x)
    assert out["emb"].shape == (6,) and abs(np.linalg.norm(out["emb"]) - 1.0) < 1e-5
    longer = np.concatenate([x, np.ones(4000, np.float32)])  # past the 0.25 s cap: must not change anything
    np.testing.assert_array_equal(enc.embed(longer)["emb"], out["emb"])


def test_a_tiny_audeering_model_gives_three_dims_and_the_pooled_layer():
    cfg = tiny_config("wav2vec2")
    enc = E.Encoder(cfg, tiny_weights(cfg, "audeering"), head="audeering", max_s=30.0)
    out = enc.embed(np.random.default_rng(6).standard_normal(3000).astype(np.float32) * 0.1)
    assert out["avd"].shape == (3,) and out["pooled"].shape == (16,)


def test_the_encoder_refuses_a_config_it_does_not_port():
    cfg = dict(tiny_config("wavlm"), do_stable_layer_norm=False)
    with pytest.raises(ValueError):
        E.Encoder(cfg, tiny_weights(tiny_config("wavlm"), "orange"), head="orange", max_s=20.0)


def test_the_pinned_models_name_a_revision_a_hash_and_a_license():
    for name, spec in E.MODELS.items():
        assert len(spec.revision) == 40 and len(spec.sha256) == 64 and len(spec.config_sha256) == 64, name
        assert spec.license in ("CC-BY-SA-3.0", "CC-BY-NC-SA-4.0", "Apache-2.0")


# ---------------------------------------------------------------- the numbers-only cache


def test_the_cache_round_trips_vectors_and_its_meta(tmp_path):
    vecs = {"c0001": np.ones(128, np.float32), "c0002": np.zeros(128, np.float32)}
    E.save_cache(tmp_path / "tbr.npz", vecs, {"model": "tbr"})
    got, meta = E.load_cache(tmp_path / "tbr.npz")
    assert set(got) == set(vecs) and meta["model"] == "tbr" and meta["n"] == 2 and meta["dim"] == 128
    assert meta["schema"] == E.CACHE_SCHEMA


@pytest.mark.parametrize(
    "key,value",
    [
        ("c0001", np.zeros(16000, np.float32)),  # audio-shaped: one second at 16 kHz
        ("c0001", np.zeros((4, 4), np.float32)),  # not a vector
        ("c0001", np.array([np.nan, 1.0], np.float32)),  # not finite
        ("/abs/c0001", np.ones(4, np.float32)),  # an absolute path as a key
        ("a/../b", np.ones(4, np.float32)),  # a parent hop
    ],
)
def test_the_cache_refuses_anything_but_short_finite_vectors_under_relative_keys(tmp_path, key, value):
    with pytest.raises(ValueError):
        E.save_cache(tmp_path / "x.npz", {key: value}, {"model": "x"})


def test_the_cache_meta_is_plain_json(tmp_path):
    E.save_cache(tmp_path / "a.npz", {"k": np.ones(3, np.float32)}, {"model": "audeering"})
    json.loads((tmp_path / "a.npz.json").read_text())
