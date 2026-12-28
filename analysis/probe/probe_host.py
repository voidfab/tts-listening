"""The encoder command line: fetch a pinned checkpoint, embed a list of clips, show what is left.

Each subcommand is one process; `embed` loads one model. `--max-gb` stops a run
that grows past it (macOS only; elsewhere the footprint is not read and nothing stops):

  probe_host.py fetch MODEL --models DIR
        download config.json and model.safetensors at the pinned revision (encoders.MODELS) into DIR/MODEL/ and check
        both sha256 values; a verified copy is kept and not downloaded again. whisper is streamed: every byte is
        hashed against the pin, only the encoder's tensors are written (SUBSET), with a sidecar of both hashes
  probe_host.py embed MODEL CLIPS LIST OUT.npz --models DIR [--budget-s S]
        one embedding per listed WAV (names relative to CLIPS), written to the numbers-only cache OUT.npz (+ .json);
        audeering also writes OUT-pooled.npz (the 1024-d mean-pooled last layer). Per-clip wall times and this
        process's footprint go to OUT.stats.json. Stops cleanly past --max-gb or after --budget-s seconds of embedding,
        keeping what it has (the summary names the stop). hubert with --layers also writes every hidden state:
        OUT-layerstats.npz (13 x 1536 mean and std a clip) and OUT-layernodes.npz (13 x N x 768 float16, 200 ms
        nodes). whisper (large-v3's encoder,
        whisper_enc.py) is embedded with --layers only: 33 x 2560 stats and its five SVQ-TR layers' 200 ms nodes
  probe_host.py drop MODEL --models DIR
        remove a fetched model's folder (whisper's file is large)
  probe_host.py disk --min-free-gb G
        the free space of the current folder's disk; exit 3 below G (run it before a fetch)

Files only: nothing plays. numpy and scipy; the checkpoints are downloaded with the standard library.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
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


def footprint_gb() -> float | None:
    """This process's physical footprint in GiB (macOS proc_pid_rusage, rusage_info_v0.ri_phys_footprint)."""
    import ctypes

    class RUsageInfoV0(ctypes.Structure):
        _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
            (n, ctypes.c_uint64)
            for n in (
                "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins",
                "ri_wired_size", "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime",
                "ri_proc_exit_abstime",
            )
        ]

    try:
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        info = RUsageInfoV0()
        if lib.proc_pid_rusage(os.getpid(), 0, ctypes.byref(info)) != 0:
            return None
        return info.ri_phys_footprint / 2**30
    except OSError:
        return None


MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024
MAX_CONFIG_BYTES = 16 * 1024 * 1024


def _validate_https_url(url: str) -> str:
    raw = str(url).strip()
    if not raw or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise ValueError("download URL is empty or contains control characters")
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise ValueError(f"download URL must use https:// with a valid host, got {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("download URL must not embed credentials")
    return raw


def _open_https(url: str, *, timeout: float = 120.0):
    safe_url = _validate_https_url(url)
    req = urllib.request.Request(safe_url, headers={"User-Agent": "voicetune-probe/1"})
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        try:
            exc.close()
        except Exception:
            pass
        raise


def _download(url: str, dst: Path) -> int:
    part = dst.with_name(dst.name + ".part")
    n = 0
    with _open_https(url, timeout=120.0) as r, _sio.open_write_atomic(part, "wb") as fh:
        while True:
            b = r.read(1 << 22)
            if not b:
                break
            fh.write(b)
            n += len(b)
    part.replace(dst)
    return n


SUBSET = {"whisper": "model.encoder."}  # keep only these tensors: the decoder is never read, and hosts are short on disk


def _read_exact(r, n: int, h) -> bytes:
    b = b""
    while len(b) < n:
        c = r.read(n - len(b))
        if not c:
            raise SystemExit("the download ended early")
        b += c
    h.update(b)
    return b


def subset_stream(r, dst: Path, prefix: str) -> dict:
    """Stream a .safetensors response, hashing every byte, and write only the tensors named `prefix...` to `dst`
    (a valid .safetensors of its own). Returns the source's sha256 and the bytes kept."""
    part = dst.with_name(dst.name + ".part")
    with _sio.open_write_atomic(part, "wb") as fh:
        got = subset_stream_to(r, fh, prefix)
    part.replace(dst)
    return got


def subset_stream_to(r, fh, prefix: str) -> dict:
    """subset_stream's body: the kept tensors, as a .safetensors, into any writable `fh` (a file, or memory)."""
    import hashlib
    import json as _json
    import struct

    h = hashlib.sha256()
    n = struct.unpack("<Q", _read_exact(r, 8, h))[0]
    if n == 0 or n > MAX_SAFETENSORS_HEADER_BYTES:
        raise ValueError(f"safetensors header length {n} outside 1..{MAX_SAFETENSORS_HEADER_BYTES}")
    header = _json.loads(_read_exact(r, n, h), parse_constant=_sio.reject_nonfinite)
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be a JSON object")
    keep = []
    for name, info in header.items():
        if name == "__metadata__" or not name.startswith(prefix):
            continue
        if not isinstance(info, dict):
            raise ValueError(f"invalid tensor header entry for {name!r}")
        offs = info.get("data_offsets")
        if (
            not isinstance(offs, list)
            or len(offs) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) for x in offs)
            or offs[0] < 0
            or offs[1] < offs[0]
        ):
            raise ValueError(f"invalid data_offsets for tensor {name!r}")
        keep.append((offs, name))
    keep.sort()
    if not keep:
        raise SystemExit(f"no tensor starts with {prefix!r}")
    out_hdr, off = {}, 0
    for (s, e), name in keep:
        out_hdr[name] = {**header[name], "data_offsets": [off, off + e - s]}
        off += e - s
    hb = _json.dumps(out_hdr, allow_nan=False).encode()
    hb += b" " * (-len(hb) % 8)
    ranges = [tuple(se) for se, _ in keep]
    pos, k = 0, 0
    fh.write(struct.pack("<Q", len(hb)) + hb)
    while True:
        chunk = r.read(1 << 22)
        if not chunk:
            break
        h.update(chunk)
        end = pos + len(chunk)
        while k < len(ranges) and ranges[k][0] < end:
            s, e = ranges[k]
            fh.write(chunk[max(s, pos) - pos: min(e, end) - pos])
            if e <= end:
                k += 1
            else:
                break
        pos = end
    return {"source_sha256": h.hexdigest(), "kept_bytes": off, "tensors": len(keep)}


def stream_whisper_to_memory(spec) -> tuple[dict, dict[str, np.ndarray]]:
    """(config, encoder tensors) held in memory only: for a host with no disk to spare. config.json and the model
    file are both checked against the pin; the model is hashed byte by byte while it streams."""
    import hashlib
    import io

    base = f"https://huggingface.co/{spec.repo}/resolve/{spec.revision}"

    def get(name):
        return _open_https(f"{base}/{name}", timeout=120.0)

    with get("config.json") as r:
        raw = r.read(MAX_CONFIG_BYTES + 1)
        if len(raw) > MAX_CONFIG_BYTES:
            raise ValueError(f"config.json exceeded {MAX_CONFIG_BYTES} byte limit")
    if hashlib.sha256(raw).hexdigest() != spec.config_sha256:
        raise SystemExit(f"{spec.name} config.json: sha256 mismatch")
    buf = io.BytesIO()
    with get("model.safetensors") as r:
        got = subset_stream_to(r, buf, SUBSET[spec.name])
    if got["source_sha256"] != spec.sha256:
        raise SystemExit(f"{spec.name} model.safetensors: sha256 mismatch while streaming")
    return json.loads(raw, parse_constant=_sio.reject_nonfinite), E.read_safetensors_bytes(buf.getbuffer())


def _fetch_subset(spec, d: Path) -> str:
    """The model file reduced to SUBSET[spec.name]'s tensors, the full source verified by sha256 while streaming.
    A sidecar keeps the source's sha256 and the subset's own, so a verified subset is kept on the next fetch."""
    p, side = d / "model.safetensors", d / "model.safetensors.subset.json"
    if p.exists() and side.exists():
        meta = json.loads(_sio.read_text_safe(side), parse_constant=_sio.reject_nonfinite)
        if meta.get("source_sha256") == spec.sha256 and meta.get("subset_sha256") == E.sha256_file(p):
            return "kept (subset)"
    url = f"https://huggingface.co/{spec.repo}/resolve/{spec.revision}/model.safetensors"
    with _open_https(url, timeout=120.0) as r:
        got = subset_stream(r, p, SUBSET[spec.name])
    if got["source_sha256"] != spec.sha256:
        p.unlink()
        raise SystemExit(f"{spec.name} model.safetensors: sha256 mismatch while streaming; removed")
    _sio.write_text_atomic(side, json.dumps({"source_sha256": spec.sha256, "subset_sha256": E.sha256_file(p),
                                "prefix": SUBSET[spec.name], "kept_bytes": got["kept_bytes"]}, allow_nan=False))
    return f"streamed, kept {got['tensors']} tensors ({got['kept_bytes']} bytes)"


def cmd_drop(a) -> dict:
    """Remove a fetched model's folder (a large checkpoint fetched for one run on a host short on disk)."""
    import shutil

    d = Path(a.models) / E.MODELS[a.model].name
    existed = d.is_dir()
    if existed:
        shutil.rmtree(d)
    return {"model": a.model, "removed": existed}


def cmd_fetch(a) -> dict:
    spec = E.MODELS[a.model]
    d = Path(a.models) / spec.name
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    got = {}
    for fname, want in (("config.json", spec.config_sha256), ("model.safetensors", spec.sha256)):
        p = d / fname
        if fname == "model.safetensors" and spec.name in SUBSET:
            got[fname] = _fetch_subset(spec, d)
            continue
        if p.exists() and E.sha256_file(p) == want:
            got[fname] = "kept"
            continue
        url = f"https://huggingface.co/{spec.repo}/resolve/{spec.revision}/{fname}"
        n = _download(url, p)
        sha = E.sha256_file(p)
        if sha != want:
            p.unlink()
            raise SystemExit(f"{spec.name} {fname}: sha256 mismatch after download; removed")
        got[fname] = f"downloaded {n} bytes"
    return {"model": spec.name, "revision": spec.revision, "files": got, "sha256_ok": True,
            "wall_s": round(time.time() - t0, 1)}


def _quant(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in xs):
        raise ValueError("non-finite value refused in _quant")
    a = np.asarray(xs, dtype=np.float64)
    return {"n": len(xs), "p50": round(float(np.median(a)), 4), "mean": round(float(a.mean()), 4),
            "p90": round(float(np.percentile(a, 90)), 4), "max": round(float(a.max()), 4)}


def cmd_embed(a) -> dict:
    spec = E.MODELS[a.model]
    t0 = time.time()
    if spec.head == "whisper":
        if not a.layers:
            raise SystemExit("whisper is embedded with --layers only")
        import whisper_enc as W

        if a.stream:
            cfg, weights = stream_whisper_to_memory(spec)
            enc = W.WhisperEncoder(cfg, weights)
        else:
            enc = W.WhisperEncoder.from_dir(Path(a.models) / spec.name)
    else:
        enc = E.Encoder.from_dir(Path(a.models) / spec.name, spec)
    load_s = time.time() - t0
    names = [x.strip() for x in _sio.read_text_safe(Path(a.listing)).splitlines() if x.strip() and not x.startswith("#")]
    if a.layers and spec.head not in ("frames", "whisper"):
        raise SystemExit("--layers is ported for hubert and whisper only")
    out, pooled, frames, times, audio_s = {}, {}, {}, [], []
    lstats, lnodes = {}, {}
    stopped, peak = None, footprint_gb() or 0.0
    t_embed = time.time()
    for name in names:
        t1 = time.perf_counter()
        x = E.load16(Path(a.clips) / name)
        if a.layers:
            ly = enc.embed_layers(x)
            y = {"pooled": ly["stats"][-1][: spec.dim]}  # the last layer's mean: the pooled head's vector
            lstats[name] = ly["stats"].astype(np.float32)
            lnodes[name] = ly["nodes"].astype(np.float16)
        else:
            y = enc.embed(x)
        times.append(time.perf_counter() - t1)
        audio_s.append(len(x) / E.SR)
        if spec.head == "orange":
            out[name] = y["emb"]
        elif spec.head in ("frames", "whisper"):
            out[name] = y["pooled"]
            if "frames" in y:
                frames[name] = y["frames"].astype(np.float16)
        else:
            out[name], pooled[name] = y["avd"], y["pooled"]
        fp = footprint_gb()
        peak = max(peak, fp or 0.0)
        if fp is not None and fp > a.max_gb:
            stopped = f"footprint {fp:.2f} GB over {a.max_gb} after {len(out)}"
            break
        if a.budget_s and time.time() - t_embed > a.budget_s:
            stopped = f"budget {a.budget_s} s reached after {len(out)}"
            break
    meta = {"model": spec.name, "repo": spec.repo, "revision": spec.revision, "sha256": spec.sha256,
            "license": spec.license, "front_end": {"sr": E.SR, "max_s": spec.max_s, "resampler": "hann-sinc-6-0.99"}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    what = {"orange": "emb", "audeering": "avd", "frames": "pooled", "whisper": "pooled"}[spec.head]
    E.save_cache(Path(a.out), out, {**meta, "what": what})
    if frames:  # hidden-state matrices (float16, one row per 100 ms): large, keep them out of git
        with _sio.open_write_atomic(Path(str(a.out).removesuffix(".npz") + "-frames.npz"), "wb") as _fh:
            np.savez(_fh, **frames)
    if lstats:  # every hidden state (--layers): large, keep them out of git
        with _sio.open_write_atomic(Path(str(a.out).removesuffix(".npz") + "-layerstats.npz"), "wb") as _fh:
            np.savez(_fh, **lstats)
        with _sio.open_write_atomic(Path(str(a.out).removesuffix(".npz") + "-layernodes.npz"), "wb") as _fh:
            np.savez(_fh, **lnodes)
    if pooled:
        E.save_cache(Path(str(a.out).removesuffix(".npz") + "-pooled.npz"), pooled, {**meta, "what": "pooled"})
    stats = {"model": spec.name, "clips": len(out), "listed": len(names), "load_s": round(load_s, 2),
             "embed_wall_s": round(time.time() - t_embed, 1), "per_clip_s": _quant(times),
             "audio_s": round(sum(audio_s), 1), "realtime_factor": round(sum(audio_s) / max(sum(times), 1e-9), 2),
             "peak_footprint_gb_sampled": round(peak, 2), "stopped": stopped}
    _sio.write_text_atomic(Path(str(a.out) + ".stats.json"), json.dumps(stats, indent=1, allow_nan=False))
    return stats


def cmd_disk(a) -> dict:
    import shutil

    free = shutil.disk_usage(Path.cwd()).free / 1e9
    out = {"free_gb": round(free, 2), "min_free_gb": a.min_free_gb}
    if free < a.min_free_gb:
        print(json.dumps(out, allow_nan=False))
        raise SystemExit(3)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("model", choices=sorted(E.MODELS))
    f.add_argument("--models", required=True)
    e = sub.add_parser("embed")
    e.add_argument("model", choices=sorted(E.MODELS))
    e.add_argument("clips")
    e.add_argument("listing")
    e.add_argument("out")
    e.add_argument("--models", required=True)
    e.add_argument("--budget-s", type=float, default=0.0)
    e.add_argument("--stream", action="store_true", help="whisper: stream the pinned weights into memory, no disk")
    e.add_argument("--layers", action="store_true", help="hubert: also every hidden state (stats, 200 ms nodes)")
    dr = sub.add_parser("drop")
    dr.add_argument("model", choices=sorted(E.MODELS))
    dr.add_argument("--models", required=True)
    d = sub.add_parser("disk")
    d.add_argument("--min-free-gb", type=float, required=True)
    for p in (f, e, d, dr):
        p.add_argument("--max-gb", type=float, default=10.0)
    a = ap.parse_args(argv)
    fn = {"fetch": cmd_fetch, "embed": cmd_embed, "disk": cmd_disk, "drop": cmd_drop}[a.cmd]
    print(json.dumps(fn(a), allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
