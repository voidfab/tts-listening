"""Every HuBERT hidden state: the last equals `hidden`, the count is layers + 1,
the per-layer stats and 200 ms nodes have their shapes, and, where torch and transformers import, every state matches
`output_hidden_states` at random weights (no checkpoint is loaded):

    uv run --no-project --with pytest --with numpy --with scipy --with torch --with transformers \
      pytest -q analysis/probe/tests/test_hubert_layers.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import encoders as E  # noqa: E402
from test_hubert import tiny_hubert_config, tiny_hubert_weights  # noqa: E402


def _enc():
    cfg = tiny_hubert_config()
    return E.Encoder(cfg, tiny_hubert_weights(cfg), "frames", 30.0)


def test_the_last_hidden_state_is_hidden_and_there_is_one_per_block_plus_the_input():
    enc = _enc()
    x = E.zero_mean_unit_var(np.random.default_rng(5).standard_normal(16000).astype(np.float32))
    states = enc.hidden_states(x)
    assert len(states) == tiny_hubert_config()["num_hidden_layers"] + 1
    assert np.array_equal(states[-1], enc.hidden(x))
    assert all(s.shape == states[0].shape for s in states)


def test_embed_layers_gives_mean_and_std_per_layer_and_200ms_nodes():
    enc = _enc()
    x = np.random.default_rng(6).standard_normal(24000).astype(np.float32)
    y = enc.embed_layers(x)
    t = enc.hidden(E.zero_mean_unit_var(x)).shape[0]
    assert y["stats"].shape == (3, 32)
    assert y["nodes"].shape == (3, -(-t // E.NODE_POOL), 16)
    assert np.allclose(y["stats"][-1][:16], enc.embed(x)["pooled"], atol=1e-6)


def test_hidden_states_refuses_an_encoder_it_does_not_port():
    enc = _enc()
    enc.hubert = False
    with pytest.raises(ValueError):
        enc.hidden_states(np.zeros(8000, np.float32))


def test_every_hidden_state_matches_transformers_at_random_weights():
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
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for _, p in model.named_parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    state = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
    state = {k.replace("parametrizations.weight.original0", "weight_g").replace(
        "parametrizations.weight.original1", "weight_v"): v for k, v in state.items()}
    enc = E.Encoder(cfg, state, "frames", 30.0)
    x = E.zero_mean_unit_var(np.random.default_rng(8).standard_normal(8000).astype(np.float32))
    with torch.no_grad():
        ref = model(torch.from_numpy(x)[None], output_hidden_states=True).hidden_states
    ours = enc.hidden_states(x)
    assert len(ours) == len(ref)
    for a, b in zip(ours, ref, strict=True):
        assert np.max(np.abs(a - b[0].numpy())) < 1e-4
