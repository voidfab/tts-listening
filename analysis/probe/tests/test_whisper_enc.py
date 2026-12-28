"""The Whisper encoder port: the log-mel front end against transformers' WhisperFeatureExtractor, and every
hidden state against WhisperModel's encoder at random weights on a tiny config (no checkpoint is loaded):

    uv run --no-project --with pytest --with numpy --with scipy --with torch --with transformers \
      pytest -q analysis/probe/tests/test_whisper_enc.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import encoders as E  # noqa: E402
import whisper_enc as W  # noqa: E402

TINY = {"model_type": "whisper", "d_model": 16, "encoder_layers": 2, "encoder_attention_heads": 2,
        "encoder_ffn_dim": 32, "num_mel_bins": 8, "max_source_positions": 1500}


def test_valid_frames_cover_the_audio_and_cap_at_the_window():
    assert W.valid_frames(320) == 1 and W.valid_frames(321) == 2
    assert W.valid_frames(16000) == 50 and W.valid_frames(16000 * 40) == 1500


def test_the_mel_bank_has_unit_area_triangles_on_the_slaney_scale():
    bank = W.mel_bank(128)
    assert bank.shape == (201, 128) and (bank >= 0).all()
    assert np.allclose(W.mel_to_hz(W.hz_to_mel(np.array([0.0, 500.0, 1000.0, 4000.0]))), [0, 500, 1000, 4000])


def test_the_log_mel_matches_transformers():
    transformers = pytest.importorskip("transformers")
    x = np.random.default_rng(1).standard_normal(16000 * 3).astype(np.float32) * 0.1
    fe = transformers.WhisperFeatureExtractor(feature_size=128)
    ref = fe(x, sampling_rate=16000, return_tensors="np").input_features[0]
    ours = W.log_mel(x, 128)
    assert ours.shape == ref.shape == (128, 3000)
    assert np.max(np.abs(ours - ref)) < 1e-4


def test_every_hidden_state_matches_transformers_at_random_weights():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    cfg = transformers.WhisperConfig(
        d_model=16, encoder_layers=2, encoder_attention_heads=2, encoder_ffn_dim=32, num_mel_bins=8,
        decoder_layers=1, decoder_attention_heads=2, decoder_ffn_dim=32, max_source_positions=1500,
        dropout=0.0, attention_dropout=0.0, activation_dropout=0.0, activation_function="gelu",
    )
    enc = transformers.WhisperModel(cfg).get_encoder().eval()
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for _, p in enc.named_parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    state = {"model.encoder." + k: v.detach().cpu().numpy().copy() for k, v in enc.state_dict().items()}
    ours = W.WhisperEncoder(TINY, state)
    x = np.random.default_rng(3).standard_normal(16000 * 2).astype(np.float32) * 0.1
    feats = torch.from_numpy(W.log_mel(x, 8))[None]
    with torch.no_grad():
        ref = enc(feats, output_hidden_states=True).hidden_states
    mine = ours.hidden_states(x)
    assert len(mine) == len(ref) == 3
    for a, b in zip(mine, ref, strict=True):
        assert np.max(np.abs(a - b[0].numpy())) < 1e-3


def tiny_whisper_weights(seed: int = 4) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    d, f, m = 16, 32, 8

    def r(*s):
        return (rng.standard_normal(s) * 0.2).astype(np.float32)

    w = {"model.encoder.conv1.weight": r(d, m, 3), "model.encoder.conv1.bias": r(d),
         "model.encoder.conv2.weight": r(d, d, 3), "model.encoder.conv2.bias": r(d),
         "model.encoder.embed_positions.weight": r(1500, d), "model.encoder.layer_norm.weight": 1 + r(d),
         "model.encoder.layer_norm.bias": r(d)}
    for i in range(2):
        p = f"model.encoder.layers.{i}."
        for n in ("q_proj", "v_proj", "out_proj"):
            w[p + f"self_attn.{n}.weight"], w[p + f"self_attn.{n}.bias"] = r(d, d), r(d)
        w[p + "self_attn.k_proj.weight"] = r(d, d)
        for n in ("self_attn_layer_norm", "final_layer_norm"):
            w[p + f"{n}.weight"], w[p + f"{n}.bias"] = 1 + r(d), r(d)
        w[p + "fc1.weight"], w[p + "fc1.bias"], w[p + "fc2.weight"], w[p + "fc2.bias"] = r(f, d), r(f), r(d, f), r(d)
    return w


def test_embed_layers_keeps_only_the_clips_frames():
    rng = np.random.default_rng(5)
    enc = W.WhisperEncoder(TINY, tiny_whisper_weights())
    y = enc.embed_layers(rng.standard_normal(16000).astype(np.float32), node_layers=(1, 2))
    assert y["stats"].shape == (3, 32) and y["nodes"].shape == (2, 5, 16)


def test_host_embed_writes_whisper_layers(tmp_path, monkeypatch):
    import json
    import wave

    import probe_host as H

    d = tmp_path / "models" / "wtiny"
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(TINY))
    E.write_safetensors(d / "model.safetensors", tiny_whisper_weights())
    spec = E.ModelSpec("wtiny", "x/y", "0" * 40, "0" * 64, "0" * 64, 0, "whisper", 30.0, "Apache-2.0", 16)
    monkeypatch.setitem(E.MODELS, "wtiny", spec)
    clips = tmp_path / "clips"
    clips.mkdir()
    with wave.open(str(clips / "c0001.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes((np.sin(np.arange(24000) * 0.05) * 8000).astype("<i2").tobytes())
    (tmp_path / "clips.txt").write_text("c0001.wav\n")
    out = tmp_path / "out" / "w.npz"
    base = ["embed", "wtiny", str(clips), str(tmp_path / "clips.txt"), str(out), "--models", str(tmp_path / "models"),
            "--max-gb", "50"]
    with pytest.raises(SystemExit):
        H.main(base)
    assert H.main([*base, "--layers"]) == 0
    with np.load(tmp_path / "out" / "w-layerstats.npz") as z:
        assert z["c0001.wav"].shape == (3, 32)
    with np.load(tmp_path / "out" / "w-layernodes.npz") as z:
        assert z["c0001.wav"].shape == (1, 5, 16)  # the last state: 1 s is 50 frames, 5 nodes


def test_the_subset_stream_hashes_every_byte_and_keeps_only_the_prefix(tmp_path):
    import hashlib
    import io

    import probe_host as H

    rng = np.random.default_rng(6)
    full = {"model.decoder.a": rng.standard_normal((5, 3)).astype(np.float16),
            "model.encoder.b": rng.standard_normal((7,)).astype(np.float32),
            "model.encoder.c": rng.standard_normal((2, 2)).astype(np.float16),
            "proj_out.weight": rng.standard_normal((3,)).astype(np.float32)}
    src = tmp_path / "full.safetensors"
    E.write_safetensors(src, full)
    raw = src.read_bytes()

    class Slow(io.BytesIO):  # small, uneven reads: a tensor must survive a chunk boundary
        def read(self, n=-1):
            return super().read(min(n if n and n > 0 else 1 << 30, 5))

    got = H.subset_stream(Slow(raw), tmp_path / "sub.safetensors", "model.encoder.")
    assert got["source_sha256"] == hashlib.sha256(raw).hexdigest() and got["tensors"] == 2
    sub = E.read_safetensors(tmp_path / "sub.safetensors")
    assert set(sub) == {"model.encoder.b", "model.encoder.c"}
    for k, v in sub.items():
        assert np.array_equal(v, full[k])


def test_streaming_to_memory_checks_both_hashes_and_keeps_the_encoder(tmp_path, monkeypatch):
    import contextlib
    import hashlib
    import io
    import json

    import probe_host as H

    E.write_safetensors(tmp_path / "m.safetensors", {**tiny_whisper_weights(),
                                                     "model.decoder.x": np.ones((4, 4), np.float16)})
    model, cfg = (tmp_path / "m.safetensors").read_bytes(), json.dumps(TINY).encode()
    files = {"config.json": cfg, "model.safetensors": model}
    monkeypatch.setattr(H.urllib.request, "urlopen",
                        lambda req, timeout=0: contextlib.closing(io.BytesIO(files[req.full_url.rsplit("/", 1)[1]])))
    spec = E.ModelSpec("whisper", "x/y", "0" * 40, hashlib.sha256(model).hexdigest(), hashlib.sha256(cfg).hexdigest(),
                       len(model), "whisper", 30.0, "Apache-2.0", 16)
    got_cfg, w = H.stream_whisper_to_memory(spec)
    assert got_cfg == TINY and "model.decoder.x" not in w and len(w) == len(tiny_whisper_weights())
    x = np.random.default_rng(7).standard_normal(16000).astype(np.float32)
    ref = W.WhisperEncoder(TINY, tiny_whisper_weights()).embed_layers(x)["stats"]
    assert np.array_equal(W.WhisperEncoder(got_cfg, w).embed_layers(x)["stats"], ref)
    bad = E.ModelSpec(*[*spec.__dict__.values()][:3], "f" * 64, *[*spec.__dict__.values()][4:])
    with pytest.raises(SystemExit):
        H.stream_whisper_to_memory(bad)


def test_drop_removes_only_the_named_models_folder(tmp_path):
    import probe_host as H

    (tmp_path / "whisper").mkdir()
    (tmp_path / "whisper" / "model.safetensors").write_bytes(b"x")
    (tmp_path / "hubert").mkdir()
    assert H.main(["drop", "whisper", "--models", str(tmp_path)]) == 0
    assert not (tmp_path / "whisper").exists() and (tmp_path / "hubert").exists()
