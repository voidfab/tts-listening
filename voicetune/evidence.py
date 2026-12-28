"""The evidence contract: a render plan frozen before any render, and exact coverage after.

A bake can flatter itself by dropping what failed: a render that errored, hit the token cap or was never scored leaves
the table, and the rate that is reported is over what survived. This module closes that door in two steps.

* `freeze` turns a render plan (one row per render: an id, the candidate it belongs to, the prompt, the seed) into a
  frozen plan: the cells, their count per candidate, and one sha256 over all of them. It is written before the first
  render and never rewritten; a receipt quotes the hash.
* `check` compares what was observed with the frozen plan. Every planned id is observed exactly once (a failed render
  is an observation, and stays in its candidate's denominator); an id the plan does not hold, a planned id that is
  absent, one that appears twice, and one whose seed, prompt or candidate disagrees with the plan are each a refusal.

A render log that appends one row per attempt (a preempted VM resumes) is read with `attempts=True`: the last attempt
of an id is the observation and the retries are counted.

Held-out lines serve two purposes that must not share a line: picking a seed, and the listen that judges the pick.
`purpose_of` splits them by a second hash of the text, and `freeze` refuses a plan where one prompt serves both.

A plan row may name a `bucket` (the kind of line: numbers and dates, spelled names, questions, long sentences). The
buckets are frozen with the plan and coverage counts each one, so a per-kind error rate has a denominator that was
fixed before the renders, and a kind that failed more often cannot be averaged away.

A frozen plan holds ids, candidate names, line numbers and seeds: no line text, no audio. It lives in the run dir
(a private folder); only its hash and its counts go into a receipt.

It imports the standard library and voicetune/_safe_io.py, nothing else, so a render machine needs those two files, both in
a folder named `voicetune`: `python voicetune/evidence.py RUN_DIR freeze|check [--name render|probe]`.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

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

SCHEMA = "voicetune-frozen-plan/1"
REPORT_SCHEMA = "voicetune-coverage/1"
CANDIDATE_KEYS = ("voice", "mood")
PROMPT_KEY = "line"
SEED_KEY = "seed"
PURPOSES = ("pick", "listen")
PURPOSE_SALT = "voicetune-purpose/1"

# name -> (the render plan, the frozen plan, the render log, the folder the renders land in), all under the run dir
PLANS: dict[str, tuple[str, str, str, str]] = {
    "render": ("plan-render.jsonl", "frozen-plan.json", "renders/manifest.jsonl", "renders"),
    "probe": ("plan-probe.jsonl", "frozen-plan-probe.json", "probe/manifest.jsonl", "probe"),
}


class PlanError(ValueError):
    """The plan cannot be frozen (a cell planned twice, a prompt with two purposes, a plan that is already frozen)."""


def purpose_of(text: str) -> str:
    """`pick` or `listen` for a held-out line, by a hash of its text that is independent of the train split's."""
    norm = " ".join(text.split())
    digest = hashlib.sha256(f"{PURPOSE_SALT}\0{norm}".encode()).digest()
    return PURPOSES[digest[0] % 2]


def _part(value: Any) -> str:
    return "-" if value is None else str(value)


def _candidate(row: Mapping[str, Any], keys: Sequence[str]) -> str:
    parts = [_part(row.get(k)) for k in keys]
    if any("|" in p for p in parts):
        raise PlanError("candidate key value may not contain '|'")
    return "|".join(parts)


def freeze(
    rows: Iterable[Mapping[str, Any]],
    *,
    candidate_keys: Sequence[str] = CANDIDATE_KEYS,
    prompt_key: str = PROMPT_KEY,
    seed_key: str = SEED_KEY,
) -> dict[str, Any]:
    """The frozen plan of `rows`. Raises PlanError when an id or a cell is planned twice."""
    cells: list[dict[str, Any]] = []
    ids: set[str] = set()
    seen: dict[tuple[str, str, str], str] = {}
    purposes: dict[str, set[str]] = {}
    for row in rows:
        if not isinstance(row, Mapping) or row.get("id") is None or not str(row["id"]).strip():
            raise PlanError("every plan row must be an object with a non-empty 'id'")
        rid = str(row["id"])
        if rid in ids:
            raise PlanError(f"the plan holds the id {rid!r} twice")
        ids.add(rid)
        cell = {
            "id": rid,
            "candidate": _candidate(row, candidate_keys),
            "prompt": _part(row.get(prompt_key)),
            "seed": _part(row.get(seed_key)),
        }
        key = (cell["candidate"], cell["prompt"], cell["seed"])
        if key in seen:
            raise PlanError(
                f"the cell {' x '.join(key)} is planned twice ({seen[key]!r} and {rid!r}): "
                "one render per candidate x prompt x seed"
            )
        seen[key] = rid
        if row.get("purpose") is not None:
            cell["purpose"] = str(row["purpose"])
            purposes.setdefault(cell["prompt"], set()).add(cell["purpose"])
        if row.get("bucket") is not None:
            cell["bucket"] = str(row["bucket"])
        cells.append(cell)
    shared = sorted(p for p, used in purposes.items() if {"pick", "listen"} <= used)
    if shared:
        raise PlanError(
            f"{len(shared)} prompts serve both pick and listen (first: {shared[0]!r}): "
            "a seed is picked on one set of held-out lines and judged on another"
        )
    cells.sort(key=lambda c: c["id"])
    canonical = json.dumps(
        [[c["id"], c["candidate"], c["prompt"], c["seed"], c.get("purpose"), c.get("bucket")] for c in cells],
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return {
        "schema": SCHEMA,
        "plan_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
        "planned": len(cells),
        "candidate_keys": list(candidate_keys),
        "prompt_key": prompt_key,
        "seed_key": seed_key,
        "candidates": dict(sorted(Counter(c["candidate"] for c in cells).items())),
        "buckets": dict(sorted(Counter(c["bucket"] for c in cells if "bucket" in c).items())),
        "prompts": len({c["prompt"] for c in cells}),
        "seeds": sorted({c["seed"] for c in cells}, key=lambda s: (len(s), s)),
        "cells": cells,
    }


def _failed(obs: Mapping[str, Any]) -> bool:
    return bool(obs.get("error")) or obs.get("status") == "failed"


def check(
    plan: Mapping[str, Any], observations: Iterable[Mapping[str, Any]], *, attempts: bool = False
) -> dict[str, Any]:
    """Coverage of a frozen plan by `observations`; `ok` only when every planned id is observed exactly once."""
    planned = {c["id"]: c for c in plan["cells"]}
    keys = plan.get("candidate_keys", list(CANDIDATE_KEYS))
    prompt_key = plan.get("prompt_key", PROMPT_KEY)
    seed_key = plan.get("seed_key", SEED_KEY)
    counts: Counter[str] = Counter()
    last: dict[str, Mapping[str, Any]] = {}
    for obs in observations:
        if not isinstance(obs, Mapping) or obs.get("id") is None or not str(obs["id"]).strip():
            raise PlanError("every observation must be an object with a non-empty 'id'")
        rid = str(obs["id"])
        counts[rid] += 1
        last[rid] = obs
    again = sorted(rid for rid, n in counts.items() if n > 1)
    unplanned = sorted(rid for rid in last if rid not in planned)
    missing = sorted(rid for rid in planned if rid not in last)
    mismatched = []
    per = {name: {"planned": n, "ok": 0, "failed": 0} for name, n in plan["candidates"].items()}
    kinds = {name: {"planned": n, "ok": 0, "failed": 0} for name, n in plan.get("buckets", {}).items()}
    failed = 0
    for rid, obs in last.items():
        cell = planned.get(rid)
        if cell is None:
            continue
        cand_parts = cell["candidate"].split("|")
        partial_cand_diff = (
            len(cand_parts) == len(keys)
            and any(k in obs and _part(obs[k]) != cand_parts[i] for i, k in enumerate(keys))
        )
        differs = (
            (seed_key in obs and _part(obs[seed_key]) != cell["seed"])
            or (prompt_key in obs and _part(obs[prompt_key]) != cell["prompt"])
            or (all(k in obs for k in keys) and _candidate(obs, keys) != cell["candidate"])
            or partial_cand_diff
        )
        if differs:
            mismatched.append(rid)
        outcome = "failed" if _failed(obs) else "ok"
        failed += outcome == "failed"
        per[cell["candidate"]][outcome] += 1
        if "bucket" in cell:
            kinds[cell["bucket"]][outcome] += 1
    mismatched.sort()
    repeated = [] if attempts else again
    return {
        "schema": REPORT_SCHEMA,
        "plan_sha256": plan["plan_sha256"],
        "ok": not (missing or unplanned or repeated or mismatched),
        "planned": len(planned),
        "observed": len(last) - len(unplanned),
        "failed": failed,
        "retried": len(again) if attempts else 0,
        "missing": missing,
        "unplanned": unplanned,
        "repeated": repeated,
        "mismatched": mismatched,
        "candidates": per,
        "buckets": kinds,
    }


def summary(report: Mapping[str, Any]) -> str:
    """One line for a refusal or a log: the counts, then each gap with its first id."""
    head = (
        f"plan {report['plan_sha256'][:12]}: {report['planned']} planned, {report['observed']} observed, "
        f"{report['failed']} failed, {report['retried']} retried"
    )
    gaps = [
        f"{len(report[k])} {k} (first: {report[k][0]})"
        for k in ("missing", "unplanned", "repeated", "mismatched")
        if report[k]
    ]
    return head + ("; " + ", ".join(gaps) if gaps else "; exact coverage")


def digest(report: Mapping[str, Any]) -> dict[str, Any]:
    """What a stage manifest and a receipt carry: the hash and the counts, never the ids."""
    out = {k: report[k] for k in ("plan_sha256", "ok", "planned", "observed", "failed", "retried")}
    out.update({k: len(report[k]) for k in ("missing", "unplanned", "repeated", "mismatched")})
    return out


# ---------------------------------------------------------------- files


MAX_PLAN_BYTES = 64 * 1024 * 1024


def _reject_nonfinite(tok: str) -> None:
    raise ValueError(f"non-finite JSON constant: {tok}")


def _plan_sha256(cells: Sequence[Mapping[str, Any]]) -> str:
    ordered = sorted(cells, key=lambda c: c["id"])
    canonical = json.dumps(
        [[c["id"], c["candidate"], c["prompt"], c["seed"], c.get("purpose"), c.get("bucket")] for c in ordered],
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    if path.is_symlink():
        raise PlanError(f"refused symlink target: {path.name}")
    text = json.dumps(payload, indent=1, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644)
    try:
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd = -1
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        if path.is_symlink():
            raise PlanError(f"refused symlink target: {path.name}")
        os.replace(tmp, path)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if path.is_symlink():
        raise PlanError(f"{path.name} may not be a symlink")
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        if path.stat().st_size > MAX_PLAN_BYTES:
            raise PlanError(f"{path.name} exceeds size limit")
        lines = _sio.read_text_safe(path, encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise PlanError(f"{path.name} could not be read: {exc}") from exc
    for lineno, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line, parse_constant=_reject_nonfinite)
        except ValueError as exc:
            raise PlanError(f"{path.name}:{lineno}: invalid JSON ({exc})") from exc
        if not isinstance(rec, dict):
            raise PlanError(f"{path.name}:{lineno}: expected JSON object")
        out.append(rec)
    return out


def _read_frozen_plan(path: Path) -> dict[str, Any]:
    if path.is_symlink():
        raise PlanError(f"{path.name} may not be a symlink")
    try:
        if path.stat().st_size > MAX_PLAN_BYTES:
            raise PlanError(f"{path.name} exceeds size limit")
        frozen = json.loads(_sio.read_text_safe(path, encoding="utf-8"), parse_constant=_reject_nonfinite)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise PlanError(f"{path.name} is unreadable or corrupt JSON: {exc}") from exc
    if not isinstance(frozen, dict) or not isinstance(frozen.get("cells"), list):
        raise PlanError(f"{path.name} is malformed: expected frozen plan object with 'cells'")
    try:
        expected = _plan_sha256(frozen["cells"])
    except (KeyError, TypeError) as exc:
        raise PlanError(f"{path.name} has malformed cell entries: {exc}") from exc
    if frozen.get("plan_sha256") != expected:
        raise PlanError(f"{path.name} failed integrity check: plan_sha256 does not match cells")
    return frozen


def freeze_file(run_dir: Path, name: str = "render") -> tuple[dict[str, Any], bool]:
    """Freeze the named plan of a run dir. Returns the plan and whether it was written now (False: already frozen,
    the same cells). Raises PlanError when the render plan is absent, a render already exists, or the plan changed."""
    source, target, log, folder = PLANS[name]
    rows = read_jsonl(run_dir / source)
    if not rows:
        raise PlanError(f"{source} is absent or empty in the run dir: run the stage's plan step first")
    plan = freeze(rows)
    path = run_dir / target
    if path.is_symlink():
        raise PlanError(f"{target} may not be a symlink")
    if path.is_file():
        frozen = _read_frozen_plan(path)
        if frozen.get("plan_sha256") == plan["plan_sha256"]:
            return frozen, False
        raise PlanError(
            f"{target} is already frozen as {str(frozen.get('plan_sha256'))[:12]} and {source} now hashes to "
            f"{plan['plan_sha256'][:12]}: a frozen plan is not rewritten; start a new run dir for a new plan"
        )
    done = run_dir / folder
    if done.is_symlink() or (run_dir / log).is_symlink():
        raise PlanError(f"{folder}/ or {log} may not be a symlink")
    if (run_dir / log).is_file() and (run_dir / log).stat().st_size or (done.is_dir() and any(done.iterdir())):
        raise PlanError(
            f"{folder}/ already holds renders: the plan is frozen before any render, or it proves nothing "
            "about what was dropped"
        )
    _atomic_write_json(path, plan)
    return plan, True


def check_file(run_dir: Path, name: str = "render", *, once: bool = False) -> dict[str, Any]:
    """Coverage of the named frozen plan by its render log. Raises PlanError when the plan was never frozen."""
    source, target, log, _ = PLANS[name]
    path = run_dir / target
    if path.is_symlink():
        raise PlanError(f"{target} may not be a symlink")
    if not path.is_file():
        raise PlanError(
            f"{target} is absent: freeze the plan before rendering (python -m voicetune.evidence RUN freeze"
            f"{'' if name == 'render' else ' --name ' + name}); it is made from {source}"
        )
    return check(_read_frozen_plan(path), read_jsonl(run_dir / log), attempts=not once)


# ---------------------------------------------------------------- CLI


def main(argv: Sequence[str], run_dir: Path) -> int:
    """`evidence freeze [--name N]` and `evidence check [--name N] [--once] [--json]`. Exit 0 ok, 1 a coverage gap,
    2 refused."""
    import argparse

    ap = argparse.ArgumentParser(prog="python -m voicetune.evidence RUN", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd, text in (("freeze", "freeze the render plan before any render"), ("check", "exact coverage after")):
        p = sub.add_parser(cmd, help=text)
        p.add_argument("--name", choices=sorted(PLANS), default="render", help="which plan of the run")
        p.add_argument("--json", action="store_true")
        if cmd == "check":
            p.add_argument("--once", action="store_true", help="refuse a second row for an id (not an attempt log)")
    a = ap.parse_args(list(argv))
    try:
        if a.cmd == "freeze":
            plan, wrote = freeze_file(run_dir, a.name)
            if a.json:
                print(json.dumps({k: v for k, v in plan.items() if k != "cells"}, indent=1, allow_nan=False))
            else:
                print(
                    f"evidence: {'frozen' if wrote else 'already frozen, unchanged'}: {plan['planned']} renders, "
                    f"{len(plan['candidates'])} candidates, {plan['prompts']} prompts, plan_sha256 "
                    f"{plan['plan_sha256']}"
                )
            return 0
        report = check_file(run_dir, a.name, once=a.once)
    except PlanError as exc:
        print(f"evidence: refused: {exc}")
        return 2
    print(json.dumps(report, indent=1, allow_nan=False) if a.json else f"evidence: {summary(report)}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":  # on a render machine, without the package: python voicetune/evidence.py RUN_DIR freeze|check ...
    if len(sys.argv) < 3:
        sys.exit("usage: evidence.py RUN_DIR freeze|check [--name render|probe] [--once] [--json]")
    sys.exit(main(sys.argv[2:], Path(sys.argv[1])))
