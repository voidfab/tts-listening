"""The HuBERT port: numpy shape and pooling checks always; parity against
transformers' HubertModel at random weights where torch and transformers are importable (no checkpoint is loaded):

    uv run --no-project --with pytest --with numpy --with scipy --with torch --with transformers \
      pytest -q analysis/probe/tests/test_hubert.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import encoders as E  # noqa: E402


def tiny_hubert_config() -> dict:
    return {
        "model_type": "hubert", "conv_dim": [8, 8], "conv_kernel": [10, 3], "conv_stride": [5, 2],
        "conv_bias": False, "feat_extract_norm": "group", "do_stable_layer_norm": False, "feat_proj_layer_norm": True,
        "hidden_size": 16, "num_attention_heads": 2, "intermediate_size": 32, "num_hidden_layers": 2,
        "num_conv_pos_embeddings": 4, "num_conv_pos_embedding_groups": 2, "layer_norm_eps": 1e-5,
    }


def tiny_hubert_weights(cfg: dict, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    def r(*shape, s=0.2):
        return (rng.standard_normal(shape) * s).astype(np.float32)

    h, inter = cfg["hidden_size"], cfg["intermediate_size"]
    w: dict[str, np.ndarray] = {}
    cin = 1
    for i, (c, k) in enumerate(zip(cfg["conv_dim"], cfg["conv_kernel"], strict=True)):
        w[f"feature_extractor.conv_layers.{i}.conv.weight"] = r(c, cin, k)
        cin = c
    w["feature_extractor.conv_layers.0.layer_norm.weight"] = 1 + r(cfg["conv_dim"][0])
    w["feature_extractor.conv_layers.0.layer_norm.bias"] = r(cfg["conv_dim"][0])
    w["feature_projection.layer_norm.weight"] = 1 + r(cin)
    w["feature_projection.layer_norm.bias"] = r(cin)
    w["feature_projection.projection.weight"] = r(h, cin)
    w["feature_projection.projection.bias"] = r(h)
    k, g = cfg["num_conv_pos_embeddings"], cfg["num_conv_pos_embedding_groups"]
    w["encoder.pos_conv_embed.conv.weight_g"] = 1 + r(1, 1, k)
    w["encoder.pos_conv_embed.conv.weight_v"] = r(h, h // g, k)
    w["encoder.pos_conv_embed.conv.bias"] = r(h)
    w["encoder.layer_norm.weight"] = 1 + r(h)
    w["encoder.layer_norm.bias"] = r(h)
    for i in range(cfg["num_hidden_layers"]):
        p = f"encoder.layers.{i}."
        for n in ("q_proj", "k_proj", "v_proj", "out_proj"):
            w[p + f"attention.{n}.weight"] = r(h, h)
            w[p + f"attention.{n}.bias"] = r(h)
        for n in ("layer_norm", "final_layer_norm"):
            w[p + f"{n}.weight"] = 1 + r(h)
            w[p + f"{n}.bias"] = r(h)
        w[p + "feed_forward.intermediate_dense.weight"] = r(inter, h)
        w[p + "feed_forward.intermediate_dense.bias"] = r(inter)
        w[p + "feed_forward.output_dense.weight"] = r(h, inter)
        w[p + "feed_forward.output_dense.bias"] = r(h)
    return w


def test_group_norm_per_channel_normalizes_each_channel_over_time():
    x = np.random.default_rng(1).standard_normal((50, 4)).astype(np.float32) * 3 + 2
    y = E.group_norm_per_channel(x, np.ones(4, np.float32), np.zeros(4, np.float32))
    assert np.allclose(y.mean(axis=0), 0, atol=1e-5) and np.allclose(y.std(axis=0), 1, atol=1e-3)


def test_window_mean_keeps_a_partial_last_window():
    h = np.arange(12, dtype=np.float32).reshape(6, 2)
    out = E.window_mean(h, 4)
    assert out.shape == (2, 2) and np.allclose(out[1], h[4:].mean(axis=0))


def test_a_tiny_hubert_gives_pooled_and_100ms_frames():
    cfg = tiny_hubert_config()
    enc = E.Encoder(cfg, tiny_hubert_weights(cfg), "frames", 30.0)
    x = np.random.default_rng(2).standard_normal(16000).astype(np.float32)
    y = enc.embed(x)
    t = enc.hidden(E.zero_mean_unit_var(x)).shape[0]
    assert y["pooled"].shape == (16,)
    assert y["frames"].shape == (-(-t // E.FRAME_POOL), 16)
    assert np.allclose(y["frames"].mean(axis=0), y["pooled"], atol=0.5)


def test_hubert_takes_only_the_frames_head_and_its_own_front_end():
    cfg = tiny_hubert_config()
    with pytest.raises(ValueError):
        E.Encoder(cfg, tiny_hubert_weights(cfg), "audeering", 30.0)
    with pytest.raises(ValueError):
        E.Encoder({**cfg, "do_stable_layer_norm": True}, tiny_hubert_weights(cfg), "frames", 30.0)


def test_the_pinned_hubert_names_its_revision_hash_and_license():
    s = E.MODELS["hubert"]
    assert s.head == "frames" and s.dim == 768 and s.license == "Apache-2.0"
    assert len(s.revision) == 40 and len(s.sha256) == 64 and len(s.config_sha256) == 64


def test_parity_with_transformers_hubert_at_random_weights():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    cfg = tiny_hubert_config()
    hf = transformers.HubertConfig(
        **{k: cfg[k] for k in ("conv_dim", "conv_kernel", "conv_stride", "conv_bias", "feat_extract_norm",
                               "do_stable_layer_norm", "feat_proj_layer_norm", "hidden_size", "num_attention_heads",
                               "intermediate_size", "num_hidden_layers", "num_conv_pos_embeddings",
                               "num_conv_pos_embedding_groups", "layer_norm_eps")},
        hidden_dropout=0.0, attention_dropout=0.0, activation_dropout=0.0, feat_proj_dropout=0.0, layerdrop=0.0,
        hidden_act="gelu", feat_extract_activation="gelu", mask_time_prob=0.0,
    )
    model = transformers.HubertModel(hf).eval()
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for _, p in model.named_parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    state = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
    state = {k.replace("parametrizations.weight.original0", "weight_g").replace(
        "parametrizations.weight.original1", "weight_v"): v for k, v in state.items()}
    enc = E.Encoder(cfg, state, "frames", 30.0)
    x = E.zero_mean_unit_var(np.random.default_rng(4).standard_normal(8000).astype(np.float32))
    with torch.no_grad():
        ref = model(torch.from_numpy(x)[None]).last_hidden_state[0].numpy()
    ours = enc.hidden(x)
    assert ours.shape == ref.shape
    assert np.max(np.abs(ours - ref)) < 1e-4


def test_the_numpy_erf_fallback_matches_scipy():
    special = pytest.importorskip("scipy.special")
    x = np.linspace(-6, 6, 2001).astype(np.float32)
    assert np.max(np.abs(E.erf_numpy(x) - special.erf(x))) < 2e-7
