"""The arena: a blind preference protocol (which of two do you prefer; rank these four).

The question is preference for the job, an instruction-following assistant voice, never "which sounds more <mood>".
See README.md beside this file for the protocol and the statistics.

  arena.py generate MANIFEST.json --out SETS.json [--pairs 4] [--ranks 2] [--rank-size 4] [--repeats 2] [--seed 1]
        [--per-sitting 12] [--no-repeat-catch]
        balanced incomplete blocks of pairs and rank sets over the manifest's entrants (schema
        voice-tune-arena-manifest/1), randomized order and slots, a few reversed repeats, sittings of at most 12
        with the repeat `page` adds counted in
  arena.py page SETS.json --out-dir DIR [--date YYYYMMDD] [--level-match off|lufs|rms] [--level-target -23]
        [--level-ceiling -1] [--sitting N] [--key-dir DIR-keys]
        one self-contained listen page per sitting (DIR/<name>-s<i>.html; file://, no server); the clips are linked
        into DIR/clips under opaque names, so neither the page nor a file name says which entrant plays. With
        --level-match (default off) each clip is a gain-only copy at one common loudness instead (arena_level.py),
        and the gain applied to each clip is written into SETS.json under `level_match`. Each page's
        private key goes to DIR-keys, beside DIR: DIR is the folder a listener is sent
  arena.py score SETS.json ANSWERS.json [...] [--bootstrap 1000] [--seed 1] [--stop-p 0.95] [--json OUT.json]
        Bradley-Terry (pairs), Plackett-Luce (ranks) and the joint fit, bootstrap intervals, P(best), the stopping
        verdict, position bias and repeat consistency; labels come from the manifest's entrants. `not_used` counts
        the answers left out and why (a call never played, a rank answered Same); an answers file whose name is not
        the sets' is refused. The repeat `page` adds to a sitting is in that page's key and not in the sets, so
        `score` counts it under `not_in_sets` and `arena_key.py decode` reads it
  arena.py simulate SETS.json --strengths S.json --out ANSWERS.json [--seed 1] [--tie-margin 0] [--left-bias 0]
        answers from a hidden Plackett-Luce listener: the planted-order check, and a dry run of the stopping rule
  arena.py demo OUT_DIR [--entrants 6] [--lines 3]
        a synthetic manifest of tone clips (no voice, no person) to try the page and the scorer end to end

Pages, sets and answers belong in a private folder, never in git.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import math
import os
import random
import re
import secrets
import shutil
import stat
import struct
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import arena_design as design  # noqa: E402
import arena_key as key_mod  # noqa: E402
import arena_level as level_mod  # noqa: E402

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

TEMPLATE = Path(__file__).resolve().parent / "arena_page.html"
ANSWERS_SCHEMA = "voice-tune-arena-answers/1"
ANYTHING_ELSE_WRONG_VALUE = key_mod.ANYTHING_ELSE_WRONG
ANYTHING_ELSE_WRONG_LABEL = "Anything else wrong"
DEFAULT_MAX_CALLS = design.MAX_PER_SITTING
DEFAULT_MAX_LISTENS = design.DEFAULT_MAX_LISTENS
_TRIAL_NUM_RE = re.compile(r"^t(\d+)$")
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)


def blind_clip(src: str, out_dir: Path, salt: str) -> str:
    """The clip under an opaque name in OUT/clips (a hard link, else a copy): a file name never names the entrant."""
    src_p = level_mod._guard_wav_path(src, field="clip input")
    out_safe = key_mod._guard_path_syntax(out_dir, "out-dir")
    if not src_p.exists():
        raise SystemExit(f"missing clip {src}")
    try:
        src_fd = os.open(src_p, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"refused symlink clip input: {src_p.name}") from None
        raise
    try:
        src_st = os.fstat(src_fd)
        if not stat.S_ISREG(src_st.st_mode):
            raise ValueError(f"refused non-regular clip input: {src_p.name}")
        name = hashlib.sha256(f"{salt}|{src_p.resolve()}".encode()).hexdigest()[:16] + src_p.suffix.lower()
        dst = level_mod._guard_wav_path(out_safe / "clips" / name, field="clip output")
        if dst.exists():
            if not dst.is_file():
                raise ValueError(f"refused non-regular clip output: {dst.name}")
            return f"clips/{name}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.parent.is_symlink():
            raise ValueError(f"refused symlink ancestor for clip output: {dst.parent.name}")
        tmp = dst.parent / f".{dst.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
        dst_fd = -1
        try:
            linked = False
            try:
                if os.link in os.supports_follow_symlinks:
                    os.link(src_p, tmp, follow_symlinks=False)
                else:
                    os.link(src_p, tmp)
                tmp_st = os.lstat(tmp)
                if not stat.S_ISREG(tmp_st.st_mode) or (tmp_st.st_dev, tmp_st.st_ino) != (src_st.st_dev, src_st.st_ino):
                    raise ValueError(f"clip input changed during link: {src_p.name}")
                linked = True
            except OSError:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
            if not linked:
                dst_fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW, 0o644)
                os.fchmod(dst_fd, 0o644)
                with os.fdopen(dst_fd, "wb") as out_fh:
                    dst_fd = -1
                    with os.fdopen(os.dup(src_fd), "rb") as in_fh:
                        shutil.copyfileobj(in_fh, out_fh)
                    out_fh.flush()
                    os.fsync(out_fh.fileno())
            if dst.is_symlink():
                raise ValueError(f"refused symlink clip output: {dst.name}")
            os.replace(tmp, dst)
        except BaseException:
            if dst_fd >= 0:
                os.close(dst_fd)
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
    finally:
        os.close(src_fd)
    return f"clips/{name}"


def level_clips(sets: dict, out_dir: Path, salt: str, level: dict) -> dict[str, str]:
    """Gain-only copies of every clip the sets play, at one loudness, under opaque names in OUT/clips. Records the
    method, the target used and each clip's gain in sets["level_match"]; returns source path -> page path."""
    method = level.get("method", "lufs")
    if method not in ("lufs", "rms"):
        raise SystemExit(f"level match: unknown method {method!r}")
    out_safe = key_mod._guard_path_syntax(out_dir, "out-dir")
    asked, ceiling = float(level.get("target", -23.0)), float(level.get("ceiling", -1.0))
    srcs = sorted({c for t in sets["trials"] for c in t["clips"]})
    for s in srcs:
        sp = level_mod._guard_wav_path(s, field="clip input")
        if not sp.exists():
            raise SystemExit(f"missing clip {s}")
    meas = {s: level_mod.measure(Path(s), method) for s in srcs}
    target = level_mod.target_for(meas, asked, ceiling)
    rows, out = [], {}
    for s in srcs:
        gain = round(target - meas[s]["level_db"], 3)
        key = f"{salt}|level|{method}|{target}|{Path(s).resolve()}"
        rel = f"clips/{hashlib.sha256(key.encode()).hexdigest()[:16]}{Path(s).suffix.lower()}"
        clipped = level_mod.write_gain(Path(s), out_safe / rel, gain)
        after = level_mod.measure(out_safe / rel, method)
        rows.append(
            {
                "source": s,
                "page_clip": rel,
                "before_db": round(meas[s]["level_db"], 3),
                "gain_db": gain,
                "after_db": round(after["level_db"], 3),
                "peak_after_db": round(after["peak_db"], 3),
                "clipped_samples": clipped,
            }
        )
        out[s] = rel
    sets["level_match"] = {
        "method": method,
        "unit": "LUFS" if method == "lufs" else "dBFS",
        "target_asked": asked,
        "target_used": target,
        "ceiling_db": ceiling,
        "clips": rows,
    }
    return out


def key_path_for(page_path: Path) -> Path:
    """A built page's private listen key: in PAGES-keys/ beside the pages folder, or beside the page (an older build)."""
    page = Path(page_path)
    return key_mod.find_key(key_mod.key_dir_for(page.parent) / page.with_suffix(".key.json").name)


def _is_attention(trial: dict) -> bool:
    if trial.get("attention") is True:
        return True
    if trial.get("key_kind") == "attention" or trial.get("trial_kind") == "attention":
        return True
    return trial.get("expect") is not None and trial.get("expect") != "none" and trial.get("key_kind") != "catch"


def _trial_key_kind(trial: dict) -> str:
    if trial.get("key_kind"):
        return str(trial["key_kind"])
    if trial.get("trial_kind"):
        return str(trial["trial_kind"])
    if _is_attention(trial):
        return "attention"
    if trial.get("expect") == "none":
        return "catch"
    if trial.get("repeat_of"):
        return "repeat"
    if trial.get("kind") == "rank":
        return "rank"
    return "preference"


def _next_trial_id(existing_ids: set[str]) -> str:
    n = 0
    for tid in existing_ids:
        m = _TRIAL_NUM_RE.match(tid)
        if m:
            n = max(n, int(m.group(1)))
    n += 1
    while f"t{n:03d}" in existing_ids:
        n += 1
    tid = f"t{n:03d}"
    existing_ids.add(tid)
    return tid


def _has_within_page_repeat_pair(sit_trials: list[dict], sitting_num: int) -> bool:
    ids = {t["id"] for t in sit_trials}
    seen_pairs: dict[frozenset[str], list[str]] = {}
    for t in sit_trials:
        if t.get("kind") != "pair":
            continue
        rep = t.get("repeat_of")
        if isinstance(rep, str) and rep in ids:
            return True
        if isinstance(rep, dict) and int(rep.get("sitting", -1)) == sitting_num and rep.get("trial") in ids:
            return True
        clips = t.get("clips") or []
        if len(clips) == 2 and clips[0] != clips[1] and not _is_attention(t) and t.get("key_kind") != "catch":
            pair_key = frozenset(clips)
            if pair_key in seen_pairs and seen_pairs[pair_key] == list(reversed(clips)):
                return True
            seen_pairs[pair_key] = list(clips)
    return False


def _inject_repeat_catch(sit_trials: list[dict], sitting_num: int, all_ids: set[str], rng: random.Random) -> list[dict]:
    if _has_within_page_repeat_pair(sit_trials, sitting_num):
        return list(sit_trials)
    eligible = [
        t
        for t in sit_trials
        if t.get("kind") == "pair"
        and len(t.get("clips") or []) == 2
        and not _is_attention(t)
        and t.get("key_kind") != "catch"
        and t.get("expect") != "none"
        and not t.get("repeat_of")
        and t["clips"][0] != t["clips"][1]
    ]
    if not eligible:
        eligible = [
            t
            for t in sit_trials
            if t.get("kind") == "pair"
            and len(t.get("clips") or []) == 2
            and not _is_attention(t)
            and t.get("key_kind") != "catch"
            and t.get("expect") != "none"
        ]
    if not eligible:
        return list(sit_trials)
    out = list(sit_trials)
    first_half = [t for t in eligible if out.index(t) < max(1, len(out) // 2)]
    orig = rng.choice(first_half or eligible)
    rep = dict(orig)
    rep["id"] = _next_trial_id(all_ids)
    rep["entrants"] = list(reversed(orig["entrants"]))
    rep["clips"] = list(reversed(orig["clips"]))
    if isinstance(orig.get("roles"), list) and len(orig["roles"]) == 2:
        rep["roles"] = list(reversed(orig["roles"]))
    if isinstance(orig.get("a"), dict) and isinstance(orig.get("b"), dict):
        rep["a"], rep["b"] = dict(orig["b"]), dict(orig["a"])
    rep["repeat_of"] = orig["id"]
    rep["key_kind"] = "repeat"
    rep.pop("expect", None)
    rep.pop("attention", None)
    orig_idx = out.index(orig)
    gap = max(2, len(out) // 2) if len(out) >= 2 else 1
    lo = min(len(out), orig_idx + gap)
    out.insert(rng.randint(lo, len(out)), rep)
    return out


def _budget_flags(
    calls: int, listens: int, max_calls: int | None, max_listens: int | None, added_listens: int
) -> str:
    """The flags that would let this sitting through; `added_listens` is the clips of the repeat `page` added (0: none)."""
    out = []
    if added_listens and not (
        (max_calls is not None and calls - 1 > max_calls)
        or (max_listens is not None and listens - added_listens > max_listens)
    ):
        out.append("--no-repeat-catch (leaves out the repeated pair this command adds)")
    raised = []
    if max_calls is not None and calls > max_calls:
        raised.append(f"--max-calls {calls}")
    if max_listens is not None and listens > max_listens:
        raised.append(f"--max-listens {listens}")
    out.append(" and ".join(raised))
    out.append("--trim-budget (drops calls)")
    return ", or ".join(out)


def _enforce_budget(
    sit_trials: list[dict],
    sitting_num: int,
    max_calls: int | None,
    max_listens: int | None,
    trim_budget: bool,
    added_listens: int = 0,
) -> tuple[list[dict], list[str]]:
    def _over(items: list[dict]) -> bool:
        calls = len(items)
        listens = sum(len(t["clips"]) for t in items)
        return (max_calls is not None and calls > max_calls) or (max_listens is not None and listens > max_listens)

    kept = list(sit_trials)
    if not _over(kept):
        return kept, []
    calls = len(kept)
    listens = sum(len(t["clips"]) for t in kept)
    if not trim_budget:
        raise SystemExit(
            f"sitting {sitting_num}: {calls} calls / {listens} listens exceeds budget "
            f"(max_calls={max_calls}, max_listens={max_listens}); pass "
            + _budget_flags(calls, listens, max_calls, max_listens, added_listens)
        )
    protected_ids = {t["repeat_of"] for t in kept if isinstance(t.get("repeat_of"), str)} | {
        t["repeat_of"]["trial"]
        for t in kept
        if isinstance(t.get("repeat_of"), dict) and int(t["repeat_of"].get("sitting", -1)) == sitting_num
    }
    trimmed: list[str] = []
    while _over(kept):
        drop_idx = None
        for idx in range(len(kept) - 1, -1, -1):
            t = kept[idx]
            if (
                t["id"] in protected_ids
                or t.get("repeat_of")
                or _is_attention(t)
                or t.get("key_kind") == "catch"
                or t.get("expect") is not None
            ):
                continue
            drop_idx = idx
            break
        if drop_idx is None:
            raise SystemExit(
                f"sitting {sitting_num}: cannot trim within budget (max_calls={max_calls}, max_listens={max_listens}) "
                "without dropping checks or the repeated pair"
            )
        trimmed.append(kept.pop(drop_idx)["id"])
    return kept, trimmed


def _side_role(trial: dict, idx: int) -> str:
    side_key = "a" if idx == 0 else "b"
    if isinstance(trial.get(side_key), dict) and "role" in trial[side_key]:
        return str(trial[side_key]["role"])
    if isinstance(trial.get("roles"), list) and len(trial["roles"]) > idx:
        return str(trial["roles"][idx])
    return str(trial["entrants"][idx])


def _side_clip(trial: dict, idx: int) -> str:
    side_key = "a" if idx == 0 else "b"
    if isinstance(trial.get(side_key), dict) and "clip" in trial[side_key]:
        return str(trial[side_key]["clip"])
    return Path(trial["clips"][idx]).stem


def build_key(
    sets: dict,
    sitting: int,
    sit_trials: list[dict],
    page_name: str,
    page_clips_by_trial: dict[str, list[str]],
    all_trials_by_id: dict[str, dict],
    budget: dict,
    *,
    attention_other_option: bool = True,
) -> dict:
    """Build the private voice-tune-listen-key/1 document for one sitting."""
    sit_by_id = {t["id"]: t for t in sit_trials}
    rows: list[dict] = []
    for t in sit_trials:
        kind = _trial_key_kind(t)
        row: dict = {"trial": t["id"], "kind": kind}
        if "mood" in t:
            row["mood"] = t["mood"]
        if "line" in t:
            row["line"] = t["line"]
        if "expect" in t:
            row["expect"] = t["expect"]
        if "accept_anything_else_wrong" in t:
            row["accept_anything_else_wrong"] = bool(t["accept_anything_else_wrong"])
        pclips = page_clips_by_trial.get(t["id"], [])
        if t["kind"] == "pair":
            row["a"] = {
                "role": _side_role(t, 0),
                "clip": _side_clip(t, 0),
                **({"page_clip": pclips[0]} if len(pclips) > 0 else {}),
            }
            row["b"] = {
                "role": _side_role(t, 1),
                "clip": _side_clip(t, 1),
                **({"page_clip": pclips[1]} if len(pclips) > 1 else {}),
            }
            if _is_attention(t) and attention_other_option and t.get("anything_else_wrong", True):
                row["anything_else_wrong_option"] = True
        else:
            letters = "abcdef"
            row["slots"] = [
                {
                    "slot": letters[k],
                    "role": _side_role(t, k),
                    "clip": _side_clip(t, k),
                    **({"page_clip": pclips[k]} if len(pclips) > k else {}),
                }
                for k in range(len(t["entrants"]))
            ]
        rep = t.get("repeat_of")
        if rep:
            if isinstance(rep, dict):
                row["repeat_of"] = dict(rep)
            else:
                orig = sit_by_id.get(rep) or all_trials_by_id.get(rep)
                if orig and orig.get("kind") == "pair":
                    row["repeat_of"] = {
                        "name": sets["name"],
                        "sitting": orig["sitting"],
                        "trial": orig["id"],
                        "a": _side_role(orig, 0),
                        "b": _side_role(orig, 1),
                    }
                elif orig:
                    row["repeat_of"] = {
                        "name": sets["name"],
                        "sitting": orig["sitting"],
                        "trial": orig["id"],
                        "slots": [_side_role(orig, k) for k in range(len(orig["entrants"]))],
                    }
        rows.append(row)
    return {
        "schema": key_mod.KEY_SCHEMA,
        "name": sets["name"],
        "sitting": sitting,
        "page": page_name,
        "budget": budget,
        "trials": rows,
    }


def build_pages(
    sets: dict,
    out_dir: Path,
    date: str = "",
    level: dict | None = None,
    sitting: int | None = None,
    *,
    repeat_catch: bool = True,
    write_key: bool = True,
    key_dir: Path | None = None,
    max_calls: int | None = DEFAULT_MAX_CALLS,
    max_listens: int | None = DEFAULT_MAX_LISTENS,
    trim_budget: bool = False,
    attention_other_option: bool = True,
) -> list[Path]:
    """One page per sitting (or only `sitting`), with one counterbalanced repeated-pair catch and a private listen
    key file by default, in `key_dir` or in OUT_DIR-keys/ (never in the folder a listener is sent). The page carries no entrant id, no source file name and no repeat flag:
    it stays blind. Enforces `max_calls` (12) and `max_listens` (36) per sitting (refusing or trimming when asked).
    Attention calls include an explicit 'Anything else wrong' option by default."""
    labels = sets.get("answer_labels_pair")
    if labels is not None and (
        not isinstance(labels, list) or len(labels) != 3 or not all(isinstance(x, str) and x for x in labels)
    ):
        raise SystemExit("answer_labels_pair: three non-empty labels (A side, none, B side)")
    if sitting is not None and not 1 <= sitting <= sets["sittings"]:
        raise SystemExit(f"sitting {sitting}: the sets have sittings 1-{sets['sittings']}")
    if max_calls is not None and max_calls < 1:
        raise SystemExit("max_calls must be >= 1")
    if max_listens is not None and max_listens < 1:
        raise SystemExit("max_listens must be >= 1")
    raw_name = sets.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip() or "/" in raw_name or "\\" in raw_name or ".." in raw_name or "\x00" in raw_name:
        raise ValueError(f"invalid sets name for page output: {raw_name!r}")
    out_dir = key_mod._guard_path_syntax(out_dir, "out-dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    if write_key:
        key_dir = key_mod.key_dir_for(out_dir) if key_dir is None else key_dir
        key_dir = key_mod._guard_path_syntax(key_dir, "key-dir")
        key_dir.mkdir(parents=True, exist_ok=True)
    page = _sio.read_text_safe(TEMPLATE)
    salt = f"{sets['name']}|{sets.get('seed', 0)}"
    leveled = level_clips(sets, out_dir, salt, level) if level else None
    all_ids = {t["id"] for t in sets["trials"]}
    all_trials_by_id = {t["id"]: t for t in sets["trials"]}
    out = []
    for i in range(1, sets["sittings"] + 1):
        if sitting is not None and i != sitting:
            continue
        sit_trials = [dict(t) for t in sets["trials"] if t["sitting"] == i]
        planned = sum(len(t["clips"]) for t in sit_trials)
        if repeat_catch:
            sit_rng = random.Random(f"{salt}|repeat-catch|{i}")
            sit_trials = _inject_repeat_catch(sit_trials, i, all_ids, sit_rng)
        added = sum(len(t["clips"]) for t in sit_trials) - planned
        sit_trials, trimmed = _enforce_budget(sit_trials, i, max_calls, max_listens, trim_budget, added)
        page_clips_by_trial: dict[str, list[str]] = {}
        trials = []
        for t in sit_trials:
            pclips = [leveled[c] if leveled else blind_clip(c, out_dir, salt) for c in t["clips"]]
            page_clips_by_trial[t["id"]] = pclips
            extra_options = list(t.get("extra_options") or [])
            if (
                t["kind"] == "pair"
                and _is_attention(t)
                and attention_other_option
                and t.get("anything_else_wrong", True)
                and not any(o.get("value") == ANYTHING_ELSE_WRONG_VALUE for o in extra_options)
            ):
                extra_options.append({"value": ANYTHING_ELSE_WRONG_VALUE, "label": ANYTHING_ELSE_WRONG_LABEL})
            trials.append(
                {
                    "id": t["id"],
                    "kind": t["kind"],
                    "line": t["line"],
                    "text": t.get("text", ""),
                    "clips": pclips,
                    **({"question": t["question"]} if t.get("question") else {}),
                    **({"extra_options": extra_options} if extra_options else {}),
                }
            )
        total_listens = sum(len(t["clips"]) for t in trials)
        budget = {
            "calls": len(trials),
            "max_calls": max_calls,
            "listens": total_listens,
            "max_listens": max_listens,
            **({"trimmed": trimmed} if trimmed else {}),
        }
        page_budget = {
            "calls": len(trials),
            "max_calls": max_calls,
            "listens": total_listens,
            "max_listens": max_listens,
            **({"trimmed": len(trimmed)} if trimmed else {}),
        }
        data = {
            "name": sets["name"],
            "eyebrow": f"{sets['name']} · preference arena · private",
            "purpose": sets["purpose"],
            "question_pair": sets["question_pair"],
            "question_rank": sets["question_rank"],
            "sitting": i,
            "of": sets["sittings"],
            "budget": page_budget,
            "trials": trials,
            "export_name": f"{sets['name']}-s{i}_{date}.json" if date else f"{sets['name']}-s{i}.json",
            **({"answer_labels": labels} if labels else {}),
        }
        p = out_dir / f"{sets['name']}-s{i}.html"
        key_mod._write_text_atomic(
            p,
            page.replace("__DATA__", json.dumps(data, allow_nan=False).replace("<", "\\u003c")),  # no `</script>`, no `<!--`
            field="page",
            forbid_same_as=[],
        )
        if write_key:
            kp = key_dir / p.with_suffix(".key.json").name
            key_doc = build_key(
                sets,
                i,
                sit_trials,
                p.name,
                page_clips_by_trial,
                all_trials_by_id,
                budget,
                attention_other_option=attention_other_option,
            )
            key_mod._write_text_atomic(kp, json.dumps(key_doc, indent=1, allow_nan=False) + "\n", field="key", forbid_same_as=[p])
        out.append(p)
    return out


def read_answers(paths: list[Path]) -> list[dict]:
    rows = []
    for p in paths:
        d = key_mod._read_json_safe(Path(p), field="answers")
        if d.get("schema") != ANSWERS_SCHEMA:
            raise SystemExit(f"{p}: schema {d.get('schema')!r}, want {ANSWERS_SCHEMA!r}")
        ans = d.get("answers")
        if not isinstance(ans, list):
            raise SystemExit(f"{p}: expected answers list")
        rows.extend(ans)
    return rows


def score(
    sets: dict,
    answers: list[dict],
    *,
    b: int = 1000,
    seed: int = 1,
    stop_p: float = 0.95,
) -> dict:
    import arena_fit as fit

    ids = [e["id"] for e in sets["entrants"]]
    label = {e["id"]: e.get("label", e["id"]) for e in sets["entrants"]}
    out: dict = {
        "schema": "voice-tune-arena-score/1",
        "name": sets["name"],
        "answers": len(answers),
        "not_used": fit.not_used(sets, answers),
    }
    for name, kinds in (
        ("joint", ("pair", "rank")),
        ("bradley_terry", ("pair",)),
        ("plackett_luce", ("rank",)),
    ):
        obs = fit.observations(sets, answers, kinds)
        tab = fit.table(obs, ids, b=b, seed=seed, stop_p=stop_p)
        for r in tab["rows"]:
            r["label"] = label[r["entrant"]]
        out[name] = tab
    out["position_bias"] = fit.position_bias(sets, answers)
    out["consistency"] = fit.consistency(sets, answers)
    return out


def _tone(path: Path, hz: float, seconds: float, sr: int = 16000) -> None:
    dst = level_mod._guard_wav_path(path, field="demo clip")
    if dst.exists() and not dst.is_file():
        raise ValueError(f"refused non-regular demo clip output: {dst.name}")
    n = int(sr * seconds)
    frames = b"".join(
        struct.pack(
            "<h",
            int(8000 * math.sin(2 * math.pi * hz * i / sr) * min(1.0, i / 800, (n - i) / 800)),
        )
        for i in range(n)
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.parent.is_symlink():
        raise ValueError(f"refused symlink ancestor for demo clip: {dst.parent.name}")
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW, 0o644)
    try:
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "wb") as fh:
            fd = -1
            with wave.open(fh, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(frames)
            fh.flush()
            os.fsync(fh.fileno())
        if dst.is_symlink():
            raise ValueError(f"refused symlink demo clip output: {dst.name}")
        os.replace(tmp, dst)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def demo(out_dir: Path, entrants: int = 6, lines: int = 3) -> Path:
    """A manifest of synthetic tone clips: entrant k is a tone at 220 * 2^(k/12) Hz, a little longer per line."""
    if isinstance(entrants, bool) or not isinstance(entrants, int) or entrants < 2:
        raise ValueError(f"entrants must be an int >= 2, got {entrants!r}")
    if isinstance(lines, bool) or not isinstance(lines, int) or lines < 1:
        raise ValueError(f"lines must be an int >= 1, got {lines!r}")
    out_safe = key_mod._guard_path_syntax(Path(out_dir), "out-dir")
    clip_dir = key_mod._guard_path_syntax(out_safe / "clips", "clips")
    clip_dir.mkdir(parents=True, exist_ok=True)
    ents, clips = [], []
    for k in range(entrants):
        eid = f"e{k + 1:02d}"
        ents.append({"id": eid, "label": f"tone {k + 1}"})
        for ln in range(1, lines + 1):
            p = clip_dir / f"{eid}-l{ln}.wav"
            _tone(p, 220 * 2 ** (k / 12), 0.6 + 0.2 * ln)
            clips.append(
                {
                    "entrant": eid,
                    "line": ln,
                    "text": f"Synthetic line {ln}.",
                    "path": f"clips/{p.name}",
                }
            )
    m = {
        "schema": design.MANIFEST_SCHEMA,
        "name": "demo-arena",
        "entrants": ents,
        "clips": clips,
    }
    path = out_safe / "manifest.json"
    key_mod._write_text_atomic(path, json.dumps(m, indent=1, allow_nan=False) + "\n", field="manifest", forbid_same_as=[])
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("manifest", type=Path)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--pairs", type=int, default=4, help="pair trials per entrant")
    g.add_argument("--ranks", type=int, default=2, help="rank-set trials per entrant")
    g.add_argument("--rank-size", type=int, default=4)
    g.add_argument("--repeats", type=int, default=2)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--per-sitting", type=int, default=design.MAX_PER_SITTING)
    g.add_argument(
        "--max-listens",
        type=int,
        default=design.DEFAULT_MAX_LISTENS,
        help="max clip listens per sitting beside --per-sitting (0 for no listen cap)",
    )
    g.add_argument(
        "--no-repeat-catch",
        action="store_true",
        help="leave no room for the repeated pair `page` adds (then give `page` the same flag)",
    )
    pg = sub.add_parser("page")
    pg.add_argument("sets", type=Path)
    pg.add_argument("--out-dir", type=Path, required=True)
    pg.add_argument("--date", default="")
    pg.add_argument(
        "--level-match",
        choices=("off", "lufs", "rms"),
        default="off",
        help="play gain-only copies at one loudness (off: link the renders, as before)",
    )
    pg.add_argument("--level-target", type=float, default=-23.0, help="LUFS (dBFS for rms); lowered to fit the ceiling")
    pg.add_argument("--level-ceiling", type=float, default=-1.0, help="no clip's peak above this after its gain")
    pg.add_argument("--sitting", type=int, help="build only this sitting's page")
    pg.add_argument("--no-repeat-catch", action="store_true", help="skip the default within-page repeated-pair catch")
    pg.add_argument("--no-key", action="store_true", help="do not write each page's private key file")
    pg.add_argument("--key-dir", type=Path, help="folder for key files (default: OUT_DIR-keys, beside OUT_DIR)")
    pg.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS, help="per-sitting call cap (default 12)")
    pg.add_argument(
        "--max-listens",
        type=int,
        default=DEFAULT_MAX_LISTENS,
        help="per-sitting clip listen budget (default 36; 0 for no listen cap)",
    )
    pg.add_argument(
        "--trim-budget",
        action="store_true",
        help="trim trailing non-check trials instead of refusing when a sitting exceeds budget",
    )
    pg.add_argument(
        "--no-attention-other",
        action="store_true",
        help="omit the 'Anything else wrong' option on attention calls",
    )
    s = sub.add_parser("score")
    s.add_argument("sets", type=Path)
    s.add_argument("answers", type=Path, nargs="+")
    s.add_argument("--bootstrap", type=int, default=1000)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--stop-p", type=float, default=0.95)
    s.add_argument("--json", type=Path)
    sm = sub.add_parser("simulate")
    sm.add_argument("sets", type=Path)
    sm.add_argument(
        "--strengths",
        type=Path,
        required=True,
        help='{"entrant id": log-strength, ...}',
    )
    sm.add_argument("--out", type=Path, required=True)
    sm.add_argument("--seed", type=int, default=1)
    sm.add_argument("--tie-margin", type=float, default=0.0)
    sm.add_argument("--left-bias", type=float, default=0.0)
    d = sub.add_parser("demo")
    d.add_argument("out_dir", type=Path)
    d.add_argument("--entrants", type=int, default=6)
    d.add_argument("--lines", type=int, default=3)
    a = ap.parse_args(argv)

    if a.cmd == "generate":
        try:
            sets = design.generate(
                design.load_manifest(a.manifest),
                pairs_per_entrant=a.pairs,
                ranks_per_entrant=a.ranks,
                rank_size=a.rank_size,
                repeats=a.repeats,
                seed=a.seed,
                per_sitting=a.per_sitting,
                max_listens=None if a.max_listens == 0 else a.max_listens,
                repeat_catch=not a.no_repeat_catch,
            )
            key_mod._write_text_atomic(
                a.out,
                json.dumps(sets, indent=1, allow_nan=False) + "\n",
                field="out",
                forbid_same_as=[a.manifest],
            )
        except (design.DesignError, key_mod.KeyMismatch, ValueError, TypeError, OSError) as e:
            print(f"arena: {e}", file=sys.stderr)
            return 2
        print(
            json.dumps(
                {
                    "sets": str(a.out),
                    "sittings": sets["sittings"],
                    "balance": sets["balance"],
                },
                allow_nan=False,
            )
        )
    elif a.cmd == "page":
        try:
            sets = key_mod._read_json_safe(a.sets, field="sets")
            level = None
            if a.level_match != "off":
                level = {"method": a.level_match, "target": a.level_target, "ceiling": a.level_ceiling}
            pages = build_pages(
                sets,
                a.out_dir,
                a.date,
                level,
                a.sitting,
                repeat_catch=not a.no_repeat_catch,
                write_key=not a.no_key,
                key_dir=a.key_dir,
                max_calls=a.max_calls,
                max_listens=None if a.max_listens == 0 else a.max_listens,
                trim_budget=a.trim_budget,
                attention_other_option=not a.no_attention_other,
            )
            if level:
                key_mod._write_text_atomic(
                    a.sets, json.dumps(sets, indent=1, allow_nan=False) + "\n", field="sets", forbid_same_as=[]
                )
        except (key_mod.KeyMismatch, ValueError, TypeError, OSError) as err:
            print(f"refused: {err}", file=sys.stderr)
            return 2
        for p in pages:
            print(p)
        if pages and not a.no_key:
            print(f"keys (keep them from the listener): {a.key_dir or key_mod.key_dir_for(a.out_dir)}", file=sys.stderr)
        inside = sorted(p.name for p in a.out_dir.glob("*.key.json"))
        if inside:
            print(
                f"warning: {a.out_dir} holds key files, which say which clip is which; move them out before you send "
                f"that folder: {', '.join(inside)}",
                file=sys.stderr,
            )
        if level:
            lm = sets["level_match"]
            print(
                json.dumps(
                    {
                        "level_match": lm["method"],
                        "target_used": lm["target_used"],
                        "clips": len(lm["clips"]),
                        "sets": str(a.sets),
                    },
                    allow_nan=False,
                )
            )
    elif a.cmd == "score":
        try:
            protected: list[Path] = [a.sets, *a.answers]
            sets_doc = key_mod._read_json_safe(a.sets, field="sets")
            answer_rows: list[dict] = []
            for ans_path in a.answers:
                d = key_mod._read_json_safe(ans_path, field="answers")
                if d.get("schema") != ANSWERS_SCHEMA:
                    raise key_mod.KeyMismatch(f"{ans_path}: schema {d.get('schema')!r}, want {ANSWERS_SCHEMA!r}")
                if d.get("name") != sets_doc.get("name"):
                    raise key_mod.KeyMismatch(
                        f"{ans_path}: answers are for {d.get('name')!r}, the sets are {sets_doc.get('name')!r}"
                    )
                rows = d.get("answers")
                if not isinstance(rows, list):
                    raise key_mod.KeyMismatch(f"{ans_path}: expected answers list")
                answer_rows.extend(rows)
            res = score(
                sets_doc,
                answer_rows,
                b=a.bootstrap,
                seed=a.seed,
                stop_p=a.stop_p,
            )
            text = json.dumps(res, indent=1, allow_nan=False)
            if a.json is not None:
                key_mod._write_text_atomic(a.json, text + "\n", field="json", forbid_same_as=protected)
        except (key_mod.KeyMismatch, ValueError, TypeError, OSError) as err:
            print(f"refused: {err}", file=sys.stderr)
            return 2
        left_out = res.get("not_used") or {}
        if left_out.get("total"):
            why = ", ".join(f"{k} {n}" for k, n in left_out.items() if k != "total")
            hint = "; `arena_key.py decode` reads a page's own repeat" if "not_in_sets" in left_out else ""
            print(f"score: {left_out['total']} of {res['answers']} answers not used ({why}){hint}", file=sys.stderr)
        print(text)
        return 0
    elif a.cmd == "simulate":
        import arena_fit as fit

        try:
            if not math.isfinite(a.tie_margin) or a.tie_margin < 0.0:
                raise key_mod.KeyMismatch(f"tie-margin must be a finite number >= 0, got {a.tie_margin!r}")
            if not math.isfinite(a.left_bias):
                raise key_mod.KeyMismatch(f"left-bias must be a finite number, got {a.left_bias!r}")
            sets = key_mod._read_json_safe(a.sets, field="sets")
            if not isinstance(sets.get("trials"), list) or not isinstance(sets.get("name"), str):
                raise key_mod.KeyMismatch("sets: missing name or trials list")
            raw_strengths = key_mod._read_json_safe(a.strengths, field="strengths")
            strengths: dict[str, float] = {}
            for k, v in raw_strengths.items():
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    raise key_mod.KeyMismatch(f"strengths.{k}: expected finite number, got {v!r}")
                strengths[str(k)] = float(v)
            ans = fit.simulate(
                sets,
                strengths,
                seed=a.seed,
                tie_margin=a.tie_margin,
                left_bias=a.left_bias,
            )
            payload = json.dumps(
                {
                    "schema": ANSWERS_SCHEMA,
                    "name": sets["name"],
                    "sitting": 0,
                    "saved_at": "simulated",
                    "answers": ans,
                },
                indent=1,
                allow_nan=False,
            )
            key_mod._write_text_atomic(a.out, payload + "\n", field="out", forbid_same_as=[a.sets, a.strengths])
        except (key_mod.KeyMismatch, KeyError, ValueError, TypeError, OSError) as err:
            print(f"refused: {err}", file=sys.stderr)
            return 2
        print(a.out)
    else:
        try:
            print(demo(a.out_dir, a.entrants, a.lines))
        except (key_mod.KeyMismatch, ValueError, TypeError, OSError) as err:
            print(f"refused: {err}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
