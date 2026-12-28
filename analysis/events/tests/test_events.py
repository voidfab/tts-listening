"""The edge-event diagnostic on synthetic clips and a tiny random-weight tagger: no voice audio, no published model.

Run:
    uv run --with pytest --with numpy pytest analysis/events/tests -q
"""

from __future__ import annotations

import json
import math
import struct
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import events as E  # noqa: E402

SR = 24000
RNG = np.random.default_rng(11)


# ---------------------------------------------------------------- fixtures


def write_safetensors(path: Path, tensors: dict[str, np.ndarray], bf16: tuple[str, ...] = ()) -> None:
    header, blobs, off = {}, [], 0
    for name, a in tensors.items():
        if name in bf16:
            raw = (np.asarray(a, np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()
            dtype = "BF16"
        elif a.dtype == np.int64:
            raw, dtype = a.astype("<i8").tobytes(), "I64"
        else:
            raw, dtype = np.asarray(a, "<f4").tobytes(), "F32"
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def tiny_model(tmp: Path, base: int = 4, d: int = 16, layers: int = 2, classes=("breath", "lip_smack", "music")) -> Path:
    """A random-weight folder with the published layout (names, shapes, configs) at toy widths."""
    t = {}
    chans = [(1, base), (base, base), (base, 2 * base), (2 * base, 2 * base), (2 * base, 4 * base)]
    for i, (ci, co) in enumerate(chans):
        for j, cin in ((0, ci), (3, co)):
            t[f"front.{i}.net.{j}.weight"] = RNG.normal(0, 0.3, (co, cin, 3, 3)).astype(np.float32)
            t[f"front.{i}.net.{j}.bias"] = RNG.normal(0, 0.1, co).astype(np.float32)
            k = f"front.{i}.net.{j + 1}"
            t[k + ".weight"] = (1 + RNG.normal(0, 0.1, co)).astype(np.float32)
            t[k + ".bias"] = RNG.normal(0, 0.1, co).astype(np.float32)
            t[k + ".running_mean"] = RNG.normal(0, 0.1, co).astype(np.float32)
            t[k + ".running_var"] = (1 + RNG.random(co)).astype(np.float32)
            t[k + ".num_batches_tracked"] = np.array(7, np.int64)
    t["proj.weight"] = RNG.normal(0, 0.1, (d, 4 * base * 4)).astype(np.float32)
    t["proj.bias"] = np.zeros(d, np.float32)
    pos = np.arange(4000)[:, None]
    div = np.exp(np.arange(0, d, 2) * (-math.log(1e4) / d))
    pe = np.zeros((4000, d), np.float32)
    pe[:, 0::2], pe[:, 1::2] = np.sin(pos * div), np.cos(pos * div)
    t["pe"] = pe
    for i in range(layers):
        k = f"enc.layers.{i}"
        t[f"{k}.self_attn.in_proj_weight"] = RNG.normal(0, 0.1, (3 * d, d)).astype(np.float32)
        t[f"{k}.self_attn.in_proj_bias"] = np.zeros(3 * d, np.float32)
        t[f"{k}.self_attn.out_proj.weight"] = RNG.normal(0, 0.1, (d, d)).astype(np.float32)
        t[f"{k}.self_attn.out_proj.bias"] = np.zeros(d, np.float32)
        t[f"{k}.linear1.weight"] = RNG.normal(0, 0.1, (4 * d, d)).astype(np.float32)
        t[f"{k}.linear1.bias"] = np.zeros(4 * d, np.float32)
        t[f"{k}.linear2.weight"] = RNG.normal(0, 0.1, (d, 4 * d)).astype(np.float32)
        t[f"{k}.linear2.bias"] = np.zeros(d, np.float32)
        for n in ("norm1", "norm2"):
            t[f"{k}.{n}.weight"] = np.ones(d, np.float32)
            t[f"{k}.{n}.bias"] = np.zeros(d, np.float32)
    t["head.weight"] = RNG.normal(0, 0.1, (len(classes), d)).astype(np.float32)
    t["head.bias"] = np.zeros(len(classes), np.float32)
    tmp.mkdir(parents=True, exist_ok=True)
    write_safetensors(tmp / "model.safetensors", t)
    (tmp / "config.json").write_text(json.dumps({"classes": list(classes), "inline_classes": ["breath", "lip_smack"]}))
    thr = {c: 0.5 for c in classes}
    (tmp / "thresholds_sensitive.json").write_text(json.dumps(thr))
    (tmp / "thresholds.json").write_text(json.dumps(thr))
    (tmp / "detect_config.json").write_text(json.dumps({"low_ratio": 0.6}))
    return tmp


def write_wav(path: Path, x: np.ndarray, sr: int = SR) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def speech(dur: float, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(dur * SR)) / SR
    return (amp * (0.6 + 0.4 * np.abs(np.sin(np.pi * t / 0.3))) * np.sin(2 * np.pi * 150 * t)).astype(np.float32)


def zeros(dur: float) -> np.ndarray:
    return np.zeros(int(round(dur * SR)), np.float32)


def noise(dur: float, amp: float) -> np.ndarray:
    return (amp * RNG.standard_normal(int(dur * SR))).astype(np.float32)


# ---------------------------------------------------------------- the pieces


def test_safetensors_roundtrip_f32_i64_bf16(tmp_path):
    a = RNG.normal(size=(3, 4)).astype(np.float32)
    b = np.array(5, np.int64)
    c = np.array([1.0, -2.5, 0.15625], np.float32)  # exact in bf16
    write_safetensors(tmp_path / "m.safetensors", {"a": a, "b": b, "c": c}, bf16=("c",))
    got = E.read_safetensors(tmp_path / "m.safetensors")
    assert np.array_equal(got["a"], a) and int(got["b"]) == 5 and np.array_equal(got["c"], c)


def test_mel_fbank_matches_the_htk_triangles():
    fb = E.mel_fbank()
    assert fb.shape == (257, 64) and (fb >= 0).all() and fb.max() <= 1.0 + 1e-12
    peaks = fb.argmax(axis=0)
    assert (np.diff(peaks) >= 0).all()  # filters rise with frequency
    assert fb[:2].sum() == 0  # nothing under 50 Hz (bins of 31.25 Hz)
    assert fb[-1].sum() < 1e-9  # 8 kHz is the top edge: weight 0 (to rounding)


def test_log_mel_shape_and_range():
    m = E.log_mel(np.zeros(int(8.0 * 16000), np.float32))
    assert m.shape == (64, 801)
    assert float(m.min()) == -1.0  # digital zero clamps to the floor
    tone = 0.5 * np.sin(2 * np.pi * 1000 * np.arange(16000) / 16000)
    mt = E.log_mel(tone.astype(np.float32))
    assert int(mt[:, 50].argmax()) in range(15, 30)  # 1 kHz lands mid-band on the 50-8000 Hz mel axis


def test_resample_keeps_a_1khz_tone_and_kills_10khz():
    t = np.arange(SR) / SR
    low = E.resample(np.sin(2 * np.pi * 1000 * t).astype(np.float32), SR)
    high = E.resample(np.sin(2 * np.pi * 10000 * t).astype(np.float32), SR)
    assert len(low) == 16000
    mid = slice(1000, 15000)
    assert abs(float(np.sqrt(np.mean(low[mid] ** 2))) - 1 / math.sqrt(2)) < 0.01
    assert float(np.sqrt(np.mean(high[mid] ** 2))) < 0.01  # above the new Nyquist: no alias


def test_resample_44k1_keeps_a_silent_head_silent():
    """A reference clip at 44.1 kHz: 300 ms of digital zero, then a loud tone to the end. The resampled head must not
    pick up the tail (wrap-around) or ring far ahead of the onset."""
    sr = 44100
    x = np.concatenate([np.zeros(int(0.3 * sr)), 0.8 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)])
    y = E.resample(x.astype(np.float32), sr)
    assert len(y) == int(round(len(x) * 16000 / sr))
    head = y[: int(0.28 * 16000)]
    assert float(np.abs(head).max()) < 1e-3  # under -60 dBFS until 20 ms before the onset
    assert abs(float(np.sqrt(np.mean(y[8000:20000] ** 2))) - 0.8 / math.sqrt(2)) < 0.01


def test_conv3x3_matches_a_naive_loop():
    x = RNG.normal(size=(2, 6, 7)).astype(np.float32)
    w = RNG.normal(size=(3, 2, 3, 3)).astype(np.float32)
    b = RNG.normal(size=3).astype(np.float32)
    for stride in ((1, 1), (2, 1), (2, 2)):
        got = E._conv3x3(x, w, b, stride)
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        mo, to = (6 - 1) // stride[0] + 1, (7 - 1) // stride[1] + 1
        ref = np.zeros((3, mo, to), np.float32)
        for o in range(3):
            for i in range(mo):
                for j in range(to):
                    r, c = i * stride[0], j * stride[1]
                    ref[o, i, j] = (xp[:, r: r + 3, c: c + 3] * w[o]).sum() + b[o]
        assert np.allclose(got, ref, atol=1e-5), stride


def test_erf_is_close():
    xs = np.linspace(-4, 4, 81)
    assert max(abs(float(E._erf(np.array([v]))[0]) - math.erf(v)) for v in xs) < 2e-7


def test_median5_reflects_at_the_edges():
    p = np.array([[0.9], [0.1], [0.1], [0.1], [0.9], [0.9], [0.9]])
    m = E.median5(p)
    # scipy 'reflect' pads (b a | a b c ... | f g g f): frame 0 sees [0.1, 0.9, 0.9, 0.1, 0.1]
    assert m[0, 0] == pytest.approx(0.1) and m[-1, 0] == pytest.approx(0.9)


def test_class_runs_hysteresis_gap_and_floor():
    f = E.FRAME_S
    p = np.zeros(60)
    p[5:12] = 0.8  # 280 ms: kept
    p[12:14] = 0.35  # above low (0.3): the run continues
    p[20:22] = 0.8  # 80 ms, 6 frames after: joined across a 0.3 s gap
    p[40:42] = 0.8  # 80 ms alone: under the 150 ms floor
    runs = E.class_runs(p, 0.5, 0.6, gap=0.3)
    assert runs == [(5, 22)]
    assert E.class_runs(p, 1.01) == []  # a threshold above 1 switches the class off
    assert (22 - 5) * f > 0.15


def test_edge_tokens_cover_the_first_and_last_window():
    h, t = E.edge_tokens(n_tok=76, dur_s=3.0, edge_s=0.3)
    assert (h.start, h.stop) == (0, 8)  # tokens at 0.00 .. 0.28 s
    assert (t.start, t.stop) == (67, 75)  # tokens at 2.68 .. 2.96 s


def test_tail_burst_mirrors_the_head_arm():
    blob_end = np.concatenate([speech(1.5), zeros(0.3), noise(0.08, 0.3)])
    clean = np.concatenate([speech(1.5), zeros(0.3)])
    assert E.tail_burst(blob_end, SR) and not E.tail_burst(clean, SR)
    assert not E.H.lead_burst(blob_end, SR)


def test_clip_flags_names_the_edge_and_the_reason():
    side = {"frame_tags": [], "event_tags": [], "burst": False}
    e = {"head": {**side, "frame_tags": ["breath"]}, "tail": {**side, "burst": True}}
    assert E.clip_flags(e) == {"flag": True, "why": {"head": ["breath:breath"], "tail": ["blob:burst"]}}
    e = {"head": {**side, "event_tags": ["lip_smack", "music"]}, "tail": dict(side)}
    assert E.clip_flags(e) == {"flag": True, "why": {"head": ["click:lip_smack"]}}
    assert E.clip_flags({"head": dict(side), "tail": dict(side)}) == {"flag": False, "why": {}}


# ---------------------------------------------------------------- the tagger end to end (random weights)


def test_tiny_tagger_forward_shapes_and_windows(tmp_path):
    tg = E.Tagger(tiny_model(tmp_path / "m"))
    assert tg.layers == 2 and tg.classes == ["breath", "lip_smack", "music"]
    logits = tg.forward(E.log_mel(np.zeros(128000, np.float32)))
    assert logits.shape == (201, 3)  # 801 mel frames / 4 = 40 ms tokens over 8 s
    pr = tg.frame_probs(RNG.normal(0, 0.05, int(11.0 * 16000)).astype(np.float32))
    assert pr.shape == (int(11.0 / 0.04) + 1, 3) and ((pr > 0) & (pr < 1)).all()


def _gate_fixture(tmp_path):
    model = tiny_model(tmp_path / "m")
    run = tmp_path / "run"
    (run / "renders").mkdir(parents=True)
    write_wav(run / "renders" / "a.wav", np.concatenate([noise(0.08, 0.3), zeros(0.4), speech(1.5)]))
    write_wav(run / "renders" / "b.wav", np.concatenate([zeros(0.1), speech(1.5), zeros(0.2)]))
    (run / "gates.jsonl").write_text(json.dumps({"id": "a", "gate": None}) + "\n"
                                     + json.dumps({"id": "b", "gate": "pace"}) + "\n"
                                     + json.dumps({"id": "c", "gate": None}) + "\n")
    return model, run


def test_gate_with_the_switch_off_adds_diagnostic_columns_and_never_gates(tmp_path):
    model, run = _gate_fixture(tmp_path)
    tg = E.Tagger(model)
    tg.thr[:] = 0.0  # every class over threshold: the columns fill; with refusal off the gate must not change
    res = E.gate_run(run, tg, refuse=False)
    rows = [json.loads(x) for x in (run / "gates.jsonl").read_text().splitlines()]
    assert res["measured"] == 2 and res["gate_changed"] == 0 and res["refused"] == 0
    assert all("nv_refuse" not in r for r in rows)
    assert [r["gate"] for r in rows] == [None, "pace", None]
    assert rows[0]["nv_head"] == ["breath", "lip_smack"] and rows[0]["nv_profile"] == "sensitive"
    assert "nv_head" not in rows[2]  # no render: untouched


def test_cli_clips_flags_a_blob_take(tmp_path):
    model = tiny_model(tmp_path / "m")
    clips = tmp_path / "clips"
    clips.mkdir()
    write_wav(clips / "blob.wav", np.concatenate([noise(0.08, 0.3), zeros(0.3), speech(1.5), zeros(0.2)]))
    write_wav(clips / "clean.wav", np.concatenate([zeros(0.1), speech(1.5), zeros(0.2)]))
    thr = {"breath": 1.01, "lip_smack": 1.01, "music": 1.01}  # the toy tagger is off: only the energy arms speak
    (model / "thresholds_sensitive.json").write_text(json.dumps(thr))
    out = tmp_path / "flags.jsonl"
    assert E.main(["clips", str(model), str(clips), "--out", str(out)]) == 0
    rows = {r["id"]: r for r in map(json.loads, out.read_text().splitlines())}
    assert rows["blob"]["flag"] and rows["blob"]["why"] == {"head": ["blob:burst", "cut:open"]}
    assert not rows["clean"]["flag"]


def test_open_edges_find_a_take_cut_mid_sound():
    cut = speech(2.0)  # starts and ends inside the "words"
    clean = np.concatenate([zeros(0.1), speech(2.0), zeros(0.15)])
    h, t = E.open_edges(cut, SR)
    assert h > E.OPEN_REL_DB and t > E.OPEN_REL_DB
    h, t = E.open_edges(clean, SR)
    assert h < -100 and t < -100  # digital zero
    side = {"frame_tags": [], "event_tags": [], "burst": False}
    e = {"head": {**side, "open_rel_db": -5.5}, "tail": {**side, "open_rel_db": -40.0}}
    assert E.clip_flags(e) == {"flag": True, "why": {"head": ["cut:open"]}}


def test_reads_raw_pcm_and_32bit_wav(tmp_path):
    x = (0.25 * np.sin(np.arange(2400) / 10)).astype(np.float32)
    (tmp_path / "s.pcm").write_bytes((x * 32768).astype("<i2").tobytes())
    y, sr = E.read_audio(tmp_path / "s.pcm")
    assert sr == 24000 and np.allclose(y, x, atol=1e-4)
    with wave.open(str(tmp_path / "w32.wav"), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(4)
        w.setframerate(48000)
        w.writeframes(np.repeat((x * 2 ** 31).astype("<i4"), 2).tobytes())
    z, sr = E.read_audio(tmp_path / "w32.wav")
    assert sr == 48000 and np.allclose(z, x, atol=1e-6)


# ---------------------------------------------------------------- the refusing gate


def test_gate_refuses_over_the_threshold_and_keeps_an_earlier_gate(tmp_path):
    model, run = _gate_fixture(tmp_path)
    res = E.gate_run(run, E.Tagger(model), head_p=0.0, tail_p=1.0)  # every head over 0: refused at the head
    rows = [json.loads(x) for x in (run / "gates.jsonl").read_text().splitlines()]
    assert res == {"measured": 2, "head_tagged": res["head_tagged"], "tail_tagged": res["tail_tagged"],
                   "refused": 2, "gate_changed": 1, "engine": "0.6b", "head_p": 0.0, "tail_p": 1.0}
    assert [r["gate"] for r in rows] == ["nv_edge", "pace", None]  # an earlier gate keeps its name
    assert rows[0]["nv_refuse"] and rows[0]["nv_refuse_sides"] == ["head"] and rows[1]["nv_refuse"]
    assert "nv_refuse" not in rows[2]  # no render: untouched


def test_gate_defaults_are_the_calibrated_thresholds(tmp_path):
    model, run = _gate_fixture(tmp_path)
    res = E.gate_run(run, E.Tagger(model))
    assert res["head_p"] == E.REFUSE_HEAD_P and res["tail_p"] == E.REFUSE_TAIL_P
    assert 0.0 < E.REFUSE_HEAD_P < E.REFUSE_TAIL_P < 1.0


def test_refuse_sides_reads_the_edge_probabilities():
    assert E.refuse_sides(0.7, 0.2, head_p=0.6, tail_p=0.85) == ["head"]
    assert E.refuse_sides(0.6, 0.86, head_p=0.6, tail_p=0.85) == ["tail"]  # strictly above
    assert E.refuse_sides(0.9, 0.9, head_p=0.6, tail_p=0.85) == ["head", "tail"]


def test_wilson_interval():
    lo, hi = E.wilson(0, 24)
    assert lo == 0.0 and hi == pytest.approx(0.1380, abs=1e-4)
    lo, hi = E.wilson(21, 24)
    assert lo == pytest.approx(0.6900, abs=1e-4) and hi == pytest.approx(0.9566, abs=1e-4)
    assert E.wilson(0, 0) == (0.0, 1.0)


def test_pick_threshold_is_neyman_pearson_with_a_margin():
    pos = [0.2, 0.3, 0.62, 0.7, 0.8, 0.9]
    neg = [0.01, 0.05, 0.1, 0.4, 0.5, 0.58] + [0.02] * 94  # 100 negatives
    # a 1 % budget allows one refusal. (0.5, 0.58) and (0.58, 0.62) both catch 4 of 6; the rule takes the most
    # catches, then the fewest refusals, then the widest gap, so the threshold sits in (0.58, 0.62) with none refused
    t = E.pick_threshold(pos, neg, budget=0.01)
    assert 0.58 < t["t"] < 0.62 and t["catch"] == 4 and t["false_refuse"] == 0
    t0 = E.pick_threshold(pos, neg, budget=0.0)
    assert 0.58 < t0["t"] < 0.62
    loose = E.pick_threshold(pos, neg, budget=0.05)  # five allowed: every positive caught, three refused at best
    assert 0.1 < loose["t"] < 0.2 and loose["catch"] == 6 and loose["false_refuse"] == 3


def test_tail_threshold_rounds_up_past_the_clean_tails():
    assert E.tail_threshold([0.2, 0.84, 0.81]) == pytest.approx(0.85)
    assert E.tail_threshold([0.2, 0.85]) == pytest.approx(0.9)  # strictly above the highest clean tail


def _row(i, line, head, tail, burst=False):
    return {"id": f"x{i}-l{line}-s1", "head": {"p": {"breath": head}, "burst": burst}, "tail": {"p": {"breath": tail}}}


def test_calibrate_reports_in_sample_and_held_out_rates_with_intervals():
    pos = [_row(i, 1 + i % 6, 0.6 + 0.05 * (i % 6), 0.1) for i in range(24)]
    neg = [_row(100 + i, 1 + i % 6, 0.05, 0.2 + 0.01 * (i % 6)) for i in range(48)]
    neg.append(_row(999, 1, 0.95, 0.1, burst=True))  # a clean-arm render whose energy rule saw a blob: dropped
    rep = E.calibrate(pos, neg, budget=0.01)
    assert rep["negatives"] == 48 and rep["negatives_dropped_burst"] == 1 and rep["positives"] == 24
    h = rep["head"]
    assert 0.05 < h["t"] < 0.6 and h["catch"] == [24, 24] and h["false_refuse"] == [0, 48]
    assert h["held_out"]["catch"][1] == 24 and h["held_out"]["false_refuse"][1] == 48
    assert len(h["catch_ci"]) == 2 and h["catch_ci"][0] > 0.8
    t = rep["tail"]
    assert t["t"] == pytest.approx(0.3) and t["false_refuse"] == [0, 48] and t["catch"] is None
    assert [f["fit_lines"] for f in rep["folds"]] == [[1, 3, 5], [2, 4, 6]]


def test_energy_edges_flag_a_cut_reference_without_the_tagger():
    cut = speech(2.0)
    clean = np.concatenate([zeros(0.1), speech(2.0), zeros(0.15)])
    assert E.clip_flags(E.energy_edges(cut, SR)) == {"flag": True, "why": {"head": ["cut:open"], "tail": ["cut:open"]}}
    assert not E.clip_flags(E.energy_edges(clean, SR))["flag"]


def test_reference_check_rows(tmp_path):
    write_wav(tmp_path / "cut.wav", speech(2.0))
    write_wav(tmp_path / "clean.wav", np.concatenate([zeros(0.1), speech(2.0), zeros(0.15)]))
    rows = E.reference_check([tmp_path / "cut.wav", tmp_path / "clean.wav"], tagger=None)
    assert [(r["file"], r["flag"]) for r in rows] == [("cut.wav", True), ("clean.wav", False)]
    assert rows[0]["why"] == {"head": ["cut:open"], "tail": ["cut:open"]} and rows[0]["tagger"] is False


# ---------------------------------------------------------------- the gate per engine


def _rows(run):
    return [json.loads(x) for x in (run / "gates.jsonl").read_text().splitlines()]


def test_the_engines_and_their_actions():
    """The 1.7B's flagged openings sounded natural in a listening test, so the 1.7B only warns; the
    0.6B, whose bad opening the thresholds were fit on, keeps the refusal."""
    assert E.ENGINE_ACTION == {"0.6b": "refuse", "1.7b": "warn"}


def test_gate_on_the_1_7b_warns_and_never_refuses(tmp_path):
    model, run = _gate_fixture(tmp_path)
    res = E.gate_run(run, E.Tagger(model), head_p=0.0, tail_p=1.0, engine="1.7b")  # every head over its threshold
    rows = _rows(run)
    assert res["refused"] == 0 and res["warned"] == 2 and res["gate_changed"] == 0 and res["engine"] == "1.7b"
    assert [r["gate"] for r in rows] == [None, "pace", None]
    assert rows[0]["nv_warn"] and rows[0]["nv_warn_sides"] == ["head"] and rows[0]["nv_engine"] == "1.7b"
    assert all("nv_refuse" not in r for r in rows)


def test_gate_on_the_0_6b_keeps_the_refusal(tmp_path):
    model, run = _gate_fixture(tmp_path)
    res = E.gate_run(run, E.Tagger(model), head_p=0.0, tail_p=1.0, engine="0.6b")
    rows = _rows(run)
    assert res["refused"] == 2 and res["engine"] == "0.6b" and "warned" not in res
    assert rows[0]["nv_refuse"] and rows[0]["gate"] == "nv_edge" and rows[0]["nv_engine"] == "0.6b"
    assert all("nv_warn" not in r for r in rows[:2])


def test_regating_a_run_as_1_7b_clears_an_earlier_refusal(tmp_path):
    """A 1.7B run gated under the old single rule carries `nv_refuse` and `gate: nv_edge`: gating it again as the
    1.7B lifts both, and keeps a gate another check set."""
    model, run = _gate_fixture(tmp_path)
    E.gate_run(run, E.Tagger(model), head_p=0.0, tail_p=1.0, engine="0.6b")
    E.gate_run(run, E.Tagger(model), head_p=0.0, tail_p=1.0, engine="1.7b")
    rows = _rows(run)
    assert [r["gate"] for r in rows] == [None, "pace", None]
    assert all("nv_refuse" not in r and "nv_refuse_sides" not in r for r in rows)
    assert rows[0]["nv_warn"] and rows[1]["nv_warn"]


def test_a_run_with_no_gates_file_is_an_error_not_a_zero(tmp_path, capsys):
    model, run = _gate_fixture(tmp_path)
    (run / "gates.jsonl").rename(tmp_path / "elsewhere.jsonl")
    assert E.main(["gate", str(run), str(model), "--engine", "0.6b"]) == 2
    got = capsys.readouterr()
    assert got.out == "" and "gates.jsonl" in got.err and not (run / "gates.jsonl").exists()


def test_an_unknown_engine_is_refused(tmp_path):
    model, run = _gate_fixture(tmp_path)
    with pytest.raises(ValueError, match="engine"):
        E.gate_run(run, E.Tagger(model), engine="3b")


def test_cli_gate_names_the_engine(tmp_path):
    """The CLI has no default engine: a 1.7B run gated without saying so must not be refused by the 0.6B's rule."""
    model, run = _gate_fixture(tmp_path)
    with pytest.raises(SystemExit) as err:
        E.main(["gate", str(run), str(model)])
    assert err.value.code == 2
    assert E.main(["gate", str(run), str(model), "--engine", "1.7b", "--head-p", "0", "--tail-p", "1"]) == 0
    rows = _rows(run)
    assert rows[0]["nv_warn"] and rows[0]["gate"] is None and rows[0]["nv_engine"] == "1.7b"
