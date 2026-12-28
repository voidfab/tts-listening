"""The numpy port against the reference implementation at random weights (no checkpoint is loaded).

Skipped unless torch, torchaudio and transformers are importable. Run it with the version the checkpoints were saved
with:

    uv run --no-project --with pytest --with numpy --with scipy --with torch==2.6.0 --with torchaudio==2.6.0 \
      --with transformers==4.48.2 pytest -q analysis/probe/tests/test_torch_parity.py

The Orange top layers and the audeering head are written here as plain torch calls over random weights under the
checkpoints' names (affine -> ReLU -> batch norm, twice, then L2; and dense -> tanh -> out_proj on the mean-pooled last
layer).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")
transformers = pytest.importorskip("transformers")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import encoders as E  # noqa: E402
from test_encoders import tiny_config  # noqa: E402

F = torch.nn.functional
TOL = 1e-4


def _hf_config(model_type: str):
    c = tiny_config(model_type)
    common = {k: c[k] for k in ("conv_dim", "conv_kernel", "conv_stride", "conv_bias", "feat_extract_norm",
                                "do_stable_layer_norm", "hidden_size", "num_attention_heads", "intermediate_size",
                                "num_hidden_layers", "num_conv_pos_embeddings", "num_conv_pos_embedding_groups",
                                "layer_norm_eps")}
    common.update(hidden_dropout=0.0, attention_dropout=0.0, activation_dropout=0.0, feat_proj_dropout=0.0,
                  layerdrop=0.0, hidden_act="gelu", feat_extract_activation="gelu")
    if model_type == "wavlm":
        return transformers.WavLMConfig(num_buckets=c["num_buckets"], max_bucket_distance=c["max_bucket_distance"],
                                        **common), c
    return transformers.Wav2Vec2Config(**common), c


def _randomize(module, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, p in module.named_parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.2)
        for name, b in module.named_buffers():
            if name.endswith("running_mean"):
                b.copy_(torch.randn(b.shape, generator=g) * 0.2)
            elif name.endswith("running_var"):
                b.copy_(1.0 + torch.rand(b.shape, generator=g))


def _numpy_state(module, prefix: str) -> dict[str, np.ndarray]:
    return {prefix + k: v.detach().cpu().numpy().copy() for k, v in module.state_dict().items()}


def _random_weights(shapes: dict[str, tuple[int, ...]], seed: int):
    """Tensors under the checkpoint's own names; a running variance is kept positive."""
    g = torch.Generator().manual_seed(seed)
    return {k: 1.0 + torch.rand(s, generator=g) if k.endswith("running_var") else torch.randn(s, generator=g) * 0.2
            for k, s in shapes.items()}


def _orange_weights(cfg: dict, seed: int):
    wide, dim = cfg["top_interm_size"], cfg["embd_size"]
    shapes: dict[str, tuple[int, ...]] = {}
    for n, (cin, cout) in enumerate(((2 * cfg["hidden_size"], wide), (wide, dim)), start=1):
        shapes |= {f"top_layers.affine{n}.weight": (cout, cin, 1), f"top_layers.affine{n}.bias": (cout,),
                   f"top_layers.batchnorm{n}.running_mean": (cout,), f"top_layers.batchnorm{n}.running_var": (cout,)}
    return _random_weights(shapes, seed)


def _orange_reference(states, w):
    """(T, C) hidden states -> the unit-length embedding, with torch's own statistics, batch norm and L2 norm."""
    var, mean = torch.var_mean(states, dim=0)
    y = torch.hstack([mean, torch.sqrt(torch.maximum(var, torch.tensor(1e-10)))])[None]
    for n in (1, 2):
        y = F.relu(F.linear(y, w[f"top_layers.affine{n}.weight"].squeeze(-1), w[f"top_layers.affine{n}.bias"]))
        y = F.batch_norm(y, w[f"top_layers.batchnorm{n}.running_mean"], w[f"top_layers.batchnorm{n}.running_var"],
                         eps=1e-3)
    return F.normalize(y)[0]


def _audeering_weights(cfg: dict, seed: int):
    c, k = cfg["hidden_size"], cfg["num_labels"]
    return _random_weights({"classifier.dense.weight": (c, c), "classifier.dense.bias": (c,),
                            "classifier.out_proj.weight": (k, c), "classifier.out_proj.bias": (k,)}, seed)


def _audeering_reference(states, w):
    """(T, C) hidden states -> (arousal, dominance, valence) and the pooled layer."""
    pooled = torch.mean(states, 0)
    inner = torch.tanh(F.linear(pooled, w["classifier.dense.weight"], w["classifier.dense.bias"]))
    return F.linear(inner, w["classifier.out_proj.weight"], w["classifier.out_proj.bias"]), pooled


def _np(w) -> dict[str, np.ndarray]:
    return {k: v.numpy().copy() for k, v in w.items()}


def _audio(seed: int, n: int = 6000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 16000
    return (0.3 * np.sin(2 * np.pi * 180 * t) + 0.05 * rng.standard_normal(n)).astype(np.float32)


def test_wavlm_with_the_orange_top_matches_the_reference():
    hf, cfg = _hf_config("wavlm")
    torch.manual_seed(0)
    ref = transformers.WavLMModel(hf).eval()
    top = _orange_weights(cfg, 2)
    _randomize(ref, 1)
    weights = {**_numpy_state(ref, "wavlm."), **_np(top)}
    enc = E.Encoder(cfg, weights, head="orange", max_s=20.0)
    for seed in (3, 4):
        x = _audio(seed)
        xn = E.mvn_unbiased(x)
        with torch.no_grad():
            xt = torch.from_numpy(x)[None]
            xt = (xt - xt.mean(dim=1, keepdim=True)) / xt.std(dim=1, keepdim=True)
            h_ref = ref(input_values=xt).last_hidden_state
            e_ref = _orange_reference(h_ref[0], top).numpy()
        np.testing.assert_allclose(enc.hidden(xn), h_ref[0].numpy(), atol=TOL, rtol=0)
        np.testing.assert_allclose(enc.embed(x)["emb"], e_ref, atol=TOL, rtol=0)


def test_wav2vec2_with_the_audeering_head_matches_the_reference():
    hf, cfg = _hf_config("wav2vec2")
    torch.manual_seed(0)
    ref = transformers.Wav2Vec2Model(hf).eval()
    head = _audeering_weights(cfg, 6)
    _randomize(ref, 5)
    weights = {**_numpy_state(ref, "wav2vec2."), **_np(head)}
    enc = E.Encoder(cfg, weights, head="audeering", max_s=30.0)
    x = _audio(7)
    with torch.no_grad():
        xt = torch.from_numpy(E.zero_mean_unit_var(x))[None]
        y_ref, p_ref = _audeering_reference(ref(xt).last_hidden_state[0], head)
    got = enc.embed(x)
    np.testing.assert_allclose(got["pooled"], p_ref.numpy(), atol=TOL, rtol=0)
    np.testing.assert_allclose(got["avd"], y_ref.numpy(), atol=TOL, rtol=0)


def test_the_old_weight_norm_names_load_too():
    hf, cfg = _hf_config("wav2vec2")
    ref = transformers.Wav2Vec2Model(hf).eval()
    _randomize(ref, 8)
    head = _audeering_weights(cfg, 9)
    w = {**_numpy_state(ref, "wav2vec2."), **_np(head)}
    p = "wav2vec2.encoder.pos_conv_embed.conv."
    w[p + "weight_g"] = w.pop(p + "parametrizations.weight.original0")
    w[p + "weight_v"] = w.pop(p + "parametrizations.weight.original1")
    enc = E.Encoder(cfg, w, head="audeering", max_s=30.0)
    x = _audio(10)
    with torch.no_grad():
        y_ref, _ = _audeering_reference(ref(torch.from_numpy(E.zero_mean_unit_var(x))[None]).last_hidden_state[0], head)
    np.testing.assert_allclose(enc.embed(x)["avd"], y_ref.numpy(), atol=TOL, rtol=0)


def test_the_resampler_matches_torchaudio():
    import torchaudio.functional as AF

    x = _audio(11, 24000) * 0.9
    ref = AF.resample(torch.from_numpy(x), 24000, 16000).numpy()
    got = E.resample_hann(x, 24000, 16000)
    assert got.shape == ref.shape
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=0)
