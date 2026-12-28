"""The listen key and its decoder: a blind page's exported answers plus the page's private key give per-call verdicts.

A keyed page is an arena page (`arena.py page`) whose calls are all pairs. The page and its answers file stay blind:
they hold trial ids and -1 / 0 / +1 only. The key, written when the
page is built, says what played on each side, so nobody decodes by hand. It goes in a folder of its own beside the
pages folder (PAGES-keys/), never inside it: the pages folder is what a listener is sent.

  arena_key.py decode KEY.json ANSWERS.json [--prior EARLIER_ANSWERS.json ...] [--out VERDICTS.json]
        one verdict per call: the role of the side picked (-1 = A, +1 = B), `none` for 0 (a call heard but left
        unmarked exports as 0: no preference), `unheard` when a clip was never played (left out of every
        tally), `missing` when the call is absent; a check call (`expect`) passes or fails; a repeat call is read
        against the earlier sitting's answer when `--prior` gives that file. Prints the verdicts as JSON. A KEY.json
        named in the pages folder (where keys were written before) is looked for in PAGES-keys/ too, and the reverse.

The key (`voice-tune-listen-key/1`):

```json
{"schema": "voice-tune-listen-key/1", "name": "<the sets name>", "sitting": 2,
 "trials": [{"trial": "t001", "kind": "preference", "mood": "calm", "line": 6,
             "a": {"role": "res300", "clip": "<render id>"}, "b": {"role": "live", "clip": "<render id>"}},
            {"trial": "t009", "kind": "catch", "expect": "none", "a": {...}, "b": {...}},
            {"trial": "t010", "kind": "repeat", "a": {...}, "b": {...},
             "repeat_of": {"name": "<sets name>", "sitting": 1, "trial": "t001", "a": "res300", "b": "live"}}]}
```

`kind` is free text; `catch` and `attention` calls carry `expect` (a role, or `none`) and are kept out of the mood
and position tallies. Standard library only.
"""

from __future__ import annotations

import argparse
import errno
import json
import math
import os
import secrets
import stat
import sys
from pathlib import Path, PurePosixPath
from typing import Any

KEY_SCHEMA = "voice-tune-listen-key/1"
VERDICTS_SCHEMA = "voice-tune-listen-verdicts/1"
ANSWERS_SCHEMA = "voice-tune-arena-answers/1"
CHECK_KINDS = ("catch", "attention")
ANYTHING_ELSE_WRONG = "anything_else_wrong"
MAX_JSON_BYTES = 16 * 1024 * 1024
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


def key_dir_for(pages_dir: Path) -> Path:
    """Where the keys of a pages folder go by default: a sibling, so sending the pages folder sends no key."""
    d = pages_dir if pages_dir.name else Path(os.path.abspath(pages_dir))
    return d.with_name(d.name + "-keys")


def find_key(path: Path) -> Path:
    """`path`, or the same key in the other place one can be: PAGES-keys/ for PAGES/ and the reverse (an older
    key is beside its page). `path` itself when neither is there."""
    if path.exists() or path.is_symlink():
        return path
    others = [key_dir_for(path.parent) / path.name]
    if path.parent.name.endswith("-keys"):
        others.append(path.parent.with_name(path.parent.name.removesuffix("-keys")) / path.name)
    return next((p for p in others if p.is_file()), path)


class KeyMismatch(ValueError):
    """The answers file is not this key's page (schema, name, sitting or a trial id): nothing is decoded."""


def _side(answer: int) -> str:
    return "a" if answer < 0 else "b" if answer > 0 else "none"


def _role(trial: dict, side: str) -> str:
    return "none" if side == "none" else trial[side]["role"]


def _check(key: dict, answers: dict) -> None:
    if key.get("schema") != KEY_SCHEMA:
        raise KeyMismatch(f"key schema {key.get('schema')!r}, want {KEY_SCHEMA!r}")
    if answers.get("schema") != ANSWERS_SCHEMA:
        raise KeyMismatch(f"answers schema {answers.get('schema')!r}, want {ANSWERS_SCHEMA!r}")
    if answers.get("name") != key["name"] or int(answers.get("sitting", -1)) != int(key["sitting"]):
        raise KeyMismatch(
            f"answers are for {answers.get('name')!r} sitting {answers.get('sitting')}, "
            f"the key is {key['name']!r} sitting {key['sitting']}"
        )
    known = {t["trial"] for t in key["trials"]}
    stray = sorted({a["trial"] for a in answers["answers"]} - known)
    if stray:
        raise KeyMismatch(f"answers name calls the key does not have: {stray}")


def _prior_verdicts(priors: list[dict]) -> dict[tuple[str, int, str], int | str | list[int] | None]:
    """(name, sitting, trial) -> the earlier answer (None when it was never heard)."""
    out: dict[tuple[str, int, str], int | str | list[int] | None] = {}
    for p in priors:
        if p.get("schema") != ANSWERS_SCHEMA:
            raise KeyMismatch(f"prior answers schema {p.get('schema')!r}, want {ANSWERS_SCHEMA!r}")
        for a in p["answers"]:
            if not a.get("heard"):
                val: int | str | list[int] | None = None
            elif a.get("kind") == "rank" or ("order" in a and "answer" not in a):
                val = [] if (a.get("same") or not a.get("order")) else [int(i) for i in a["order"]]
            elif a.get("answer") == ANYTHING_ELSE_WRONG or a.get("anything_else_wrong"):
                val = ANYTHING_ELSE_WRONG
            elif a.get("marked", True):
                val = int(a.get("answer") or 0)
            else:
                val = 0
            out[(p["name"], int(p["sitting"]), a["trial"])] = val
    return out


def _agreement(now: str, before: str) -> str:
    if now == before:
        return "agree"
    if "none" in (now, before):
        return "half"
    return "flip"


def chi2_sf(x: float, df: int) -> float:
    """Upper tail of the chi-square distribution, in closed form for whole degrees of freedom.

    Half the degrees of freedom is a whole or a half number, so integrating by parts ends: with z = x / 2, an even df
    leaves exp(-z) (the tail at df 2) and an odd df erfc(sqrt(z)) (the tail at df 1), and every two degrees above that
    add exp(-z) z^p / Gamma(p + 1). Each term is positive, so nothing cancels."""
    if df != int(df):
        raise ValueError(f"chi2_sf: whole degrees of freedom only, got {df!r}")
    if df <= 0 or x <= 0.0:
        return 1.0
    z = x / 2.0
    powers = [k - (df % 2) / 2.0 for k in range(df % 2, (df + 1) // 2)]
    terms = [math.exp(p * math.log(z) - z - math.lgamma(p + 1.0)) for p in powers]
    if df % 2:
        terms.append(math.erfc(math.sqrt(z)))
    return min(1.0, math.fsum(terms))


def kendall_tau(x: list[str], y: list[str]) -> float:
    """Kendall's tau-a between two orderings of the same items (matches arena_fit.kendall_tau)."""
    px = {a: i for i, a in enumerate(x)}
    py = {a: i for i, a in enumerate(y)}
    items = list(px)
    conc = disc = 0
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            s = (px[items[i]] - px[items[j]]) * (py[items[i]] - py[items[j]])
            conc += s > 0
            disc += s < 0
    n = len(items) * (len(items) - 1) / 2
    return (conc - disc) / n if n else 1.0


def _full_rank_order(roles: list[str], seen: list[str]) -> list[str]:
    return list(seen) + [x for x in roles if x not in seen]


def _validate_rank_order(order: list[int], k: int, trial_id: str) -> list[int]:
    if len(order) != len(set(order)) or any(i < 0 or i >= k for i in order):
        raise KeyMismatch(f"trial {trial_id}: bad rank order {order}")
    return order


def decode(key: dict, answers: dict, priors: list[dict] | None = None) -> dict:
    """Per-call verdicts and their tallies (see the module docstring)."""
    _check(key, answers)
    got = {a["trial"]: a for a in answers["answers"]}
    prior = _prior_verdicts([answers, *(priors or [])])
    same_sitting_slots = {
        t["trial"]: [s["role"] for s in t["slots"]]
        for t in key["trials"]
        if "slots" in t and "a" not in t
    }
    rows = []
    for t in key["trials"]:
        a = got.get(t["trial"])
        row = {k: t[k] for k in ("trial", "kind", "mood", "line") if k in t}
        if "slots" in t and "a" not in t:
            slot_roles = [s["role"] for s in t["slots"]]
            row["slots"] = slot_roles
            if a is None:
                row.update(verdict="missing", picked=None)
            elif not a.get("heard"):
                row.update(verdict="unheard", picked=None, order=[])
            elif a.get("same") or not a.get("order"):
                row.update(verdict="none", picked="none", order=[], marked=bool(a.get("marked", False)))
            else:
                order = _validate_rank_order([int(i) for i in a["order"]], len(t["slots"]), t["trial"])
                ranked = [t["slots"][i]["role"] for i in order]
                row.update(
                    verdict=ranked[0],
                    picked=t["slots"][order[0]]["slot"],
                    picked_slot_index=order[0],
                    order=ranked,
                    marked=bool(a.get("marked", True)),
                )
            r = t.get("repeat_of")
            if r:
                row["repeat_of"] = {"sitting": r["sitting"], "trial": r["trial"]}
                was = prior.get((r["name"], int(r["sitting"]), r["trial"]), "absent")
                raw_orig_slots = r.get("slots")
                orig_slots: list[str] | None = None
                if isinstance(raw_orig_slots, list) and raw_orig_slots:
                    orig_slots = [s["role"] if isinstance(s, dict) else str(s) for s in raw_orig_slots]
                elif r["name"] == key["name"] and int(r["sitting"]) == int(key["sitting"]):
                    orig_slots = same_sitting_slots.get(r["trial"])
                if was == "absent":
                    row["agreement"] = "no prior"
                elif was is None or row["picked"] is None:
                    row["agreement"] = "unheard"
                elif isinstance(was, list) and orig_slots:
                    if was and row.get("order"):
                        prior_idx = _validate_rank_order(was, len(orig_slots), r["trial"])
                        prior_seen = [orig_slots[i] for i in prior_idx]
                        prior_full = _full_rank_order(orig_slots, prior_seen)
                        now_full = _full_rank_order(slot_roles, list(row["order"]))
                        row["prior_order"] = prior_seen
                        row["prior_verdict"] = prior_full[0]
                        if len(prior_full) == len(now_full) and set(prior_full) == set(now_full) and len(prior_full) >= 2:
                            row["rank_tau"] = round(kendall_tau(prior_full, now_full), 4)
                            row["same_top"] = prior_full[0] == now_full[0]
                            row["agreement"] = "agree" if row["rank_tau"] == 1.0 else ("same_top" if row["same_top"] else "flip")
                    else:
                        row["prior_order"] = []
                        row["prior_verdict"] = "none" if not was else orig_slots[was[0]]
                        row["agreement"] = _agreement(row["verdict"], row["prior_verdict"])
            rows.append(row)
            continue
        row["a"], row["b"] = t["a"]["role"], t["b"]["role"]
        if a is None:
            row.update(verdict="missing", picked=None)
        elif not a.get("heard"):
            row.update(verdict="unheard", picked=None, answer=None)
        elif a.get("answer") == ANYTHING_ELSE_WRONG or a.get("anything_else_wrong"):
            row.update(
                answer=ANYTHING_ELSE_WRONG,
                marked=True,
                picked=ANYTHING_ELSE_WRONG,
                verdict=ANYTHING_ELSE_WRONG,
            )
        else:
            v = int(a.get("answer") or 0) if a.get("marked", True) else 0
            side = _side(v)
            row.update(answer=v, marked=bool(a.get("marked", True)), picked=side, verdict=_role(t, side))
        if "expect" in t:
            row["expect"] = t["expect"]
            if row["verdict"] in ("missing", "unheard"):
                row["check"] = row["verdict"]
            elif row["verdict"] == t["expect"]:
                row["check"] = "pass"
            elif (
                row["verdict"] == ANYTHING_ELSE_WRONG
                and t.get("kind") == "attention"
                and t["expect"] != "none"
                and t.get("accept_anything_else_wrong", True)
            ):
                row["check"] = "pass"
                row["flag"] = ANYTHING_ELSE_WRONG
            else:
                row["check"] = "fail"
        r = t.get("repeat_of")
        if r:
            row["repeat_of"] = {"sitting": r["sitting"], "trial": r["trial"]}
            was = prior.get((r["name"], int(r["sitting"]), r["trial"]), "absent")
            if was == "absent":
                row["agreement"] = "no prior"
            elif was is None or row["picked"] is None:
                row["agreement"] = "unheard"
            else:
                row["prior_verdict"] = (
                    ANYTHING_ELSE_WRONG if was == ANYTHING_ELSE_WRONG else ("none" if was == 0 else r[_side(int(was))])
                )
                row["agreement"] = _agreement(row["verdict"], row["prior_verdict"])
        rows.append(row)
    return {
        "schema": VERDICTS_SCHEMA,
        "name": key["name"],
        "sitting": key["sitting"],
        "saved_at": answers.get("saved_at"),
        "trials": rows,
        "summary": summarize(rows),
    }


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided fair-coin binomial p-value (sum of outcomes no likelier than k)."""
    if n <= 0:
        return 1.0
    if k < 0 or k > n:
        raise ValueError(f"binomial count k={k} out of range [0, {n}]")
    target = math.comb(n, k)
    return min(1.0, sum(math.comb(n, i) for i in range(n + 1) if math.comb(n, i) <= target) / (1 << n))


def _rank_slot_index(row: dict) -> int | None:
    idx = row.get("picked_slot_index")
    if isinstance(idx, int) and not isinstance(idx, bool) and idx >= 0:
        return idx
    picked = row.get("picked")
    if isinstance(picked, str) and len(picked) == 1 and picked.lower() in "abcdef":
        return "abcdef".index(picked.lower())
    return None


def summarize(rows: list[dict]) -> dict:
    """Verdict counts by kind and by mood (check calls left out of the mood and position tallies), the position of
    the decisive answers, rank slot position bias & repeat agreement when rank rows are present, the check results
    and the repeat agreements."""
    by_kind: dict[str, dict[str, int]] = {}
    by_mood: dict[str, dict[str, int]] = {}
    position: dict[str, int | float | None] = {"decisive": 0, "to_a": 0, "to_b": 0}
    checks = {"pass": 0, "fail": 0, "unheard": 0}
    repeats: dict[str, int] = {}
    other_wrong = 0
    has_rank = False
    k_rank = 0
    rank_top_slot: dict[int, int] = {}
    rank_taus: list[float] = []
    rank_same_tops: list[bool] = []
    for r in rows:
        is_rank = "slots" in r and "a" not in r
        if is_rank:
            has_rank = True
        v = r["verdict"]
        if v == ANYTHING_ELSE_WRONG:
            other_wrong += 1
        k = by_kind.setdefault(r["kind"], {})
        k[v] = k.get(v, 0) + 1
        if "check" in r:
            c = "unheard" if r["check"] in ("missing", "unheard") else r["check"]
            checks[c] += 1
            continue
        if v in ("unheard", "missing"):
            continue
        if "mood" in r:
            m = by_mood.setdefault(r["mood"], {})
            m[v] = m.get(v, 0) + 1
        if is_rank:
            if v != "none" and r.get("picked") not in (None, "none"):
                slot_idx = _rank_slot_index(r)
                slots = r.get("slots") or []
                if slot_idx is not None and slot_idx < len(slots):
                    rank_top_slot[slot_idx] = rank_top_slot.get(slot_idx, 0) + 1
                    k_rank = max(k_rank, len(slots))
            if "rank_tau" in r and "same_top" in r:
                rank_taus.append(float(r["rank_tau"]))
                rank_same_tops.append(bool(r["same_top"]))
        else:
            if r["picked"] in ("a", "b"):
                position["decisive"] = int(position["decisive"] or 0) + 1
                position["to_" + r["picked"]] = int(position["to_" + r["picked"]] or 0) + 1
            if "agreement" in r:
                repeats[r["agreement"]] = repeats.get(r["agreement"], 0) + 1
    dec = int(position["decisive"] or 0)
    position["p_two_sided"] = round(binom_two_sided(int(position["to_a"] or 0), dec), 4) if dec > 0 else None
    out: dict[str, Any] = {
        "by_kind": by_kind,
        "by_mood": by_mood,
        "position": position,
        "checks": checks,
        "repeats": repeats,
        "anything_else_wrong": other_wrong,
    }
    if has_rank:
        if k_rank >= 2 and rank_top_slot:
            counts = [rank_top_slot.get(i, 0) for i in range(k_rank)]
            tot = sum(counts)
            exp = tot / k_rank
            x2 = sum((c - exp) ** 2 / exp for c in counts) if exp else 0.0
            df = k_rank - 1
            out["rank_position"] = {
                "top_pick_by_slot": counts,
                "chi2": round(x2, 3),
                "df": df,
                "p": round(chi2_sf(x2, df), 4),
            }
        rn = len(rank_taus)
        same_top = sum(rank_same_tops)
        out["rank_repeats"] = {
            "n": rn,
            "mean_tau": round(sum(rank_taus) / rn, 4) if rn > 0 else None,
            "same_top": same_top,
            "same_top_rate": round(same_top / rn, 4) if rn > 0 else None,
        }
    return out


def _reject_nonfinite(token: str) -> Any:
    raise KeyMismatch(f"non-finite JSON constant refused: {token!r}")


def _guard_path_syntax(path: Path, field: str) -> Path:
    raw = str(path)
    if not raw or "\x00" in raw or any(ord(ch) < 0x20 for ch in raw):
        raise KeyMismatch(f"{field}: invalid path")
    if ".." in PurePosixPath(raw.replace("\\", "/")).parts or ".." in path.parts:
        raise KeyMismatch(f"{field}: path traversal ('..') refused")
    if path.is_symlink():
        raise KeyMismatch(f"{field}: symlink refused ({path.name})")
    anchor = Path(path.anchor) if path.anchor else None
    for anc in path.parents:
        if (anchor is not None and (anc == anchor or anc.parent == anchor)) or anc == Path("."):
            continue
        if anc.is_symlink():
            raise KeyMismatch(f"{field}: symlink ancestor refused ({anc.name})")
    return path


def _read_json_safe(path: Path, *, field: str) -> dict[str, Any]:
    safe = _guard_path_syntax(path, field)
    try:
        fd = os.open(safe, os.O_RDONLY | _O_NOFOLLOW)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise KeyMismatch(f"{field}: symlink refused ({safe.name})") from None
        raise KeyMismatch(f"{field}: cannot open {safe.name}: {exc.strerror or exc}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise KeyMismatch(f"{field}: expected regular file ({safe.name})")
        if st.st_size > MAX_JSON_BYTES:
            raise KeyMismatch(f"{field}: file exceeds {MAX_JSON_BYTES} byte limit")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(MAX_JSON_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > MAX_JSON_BYTES:
        raise KeyMismatch(f"{field}: file exceeds {MAX_JSON_BYTES} byte limit")
    try:
        doc = json.loads(raw.decode("utf-8"), parse_constant=_reject_nonfinite)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise KeyMismatch(f"{field}: invalid JSON ({exc})") from None
    if not isinstance(doc, dict):
        raise KeyMismatch(f"{field}: expected JSON object")
    return doc


def _same_path(a: Path, b: Path) -> bool:
    try:
        if a.exists() and b.exists():
            return os.path.samefile(a, b)
    except OSError:
        pass
    return a.resolve(strict=False) == b.resolve(strict=False)


def _write_text_atomic(dest: Path, text: str, *, field: str, forbid_same_as: list[Path]) -> Path:
    safe = _guard_path_syntax(dest, field)
    for prot in forbid_same_as:
        if _same_path(prot, safe):
            raise KeyMismatch(f"{field}: refusing in-place overwrite of {prot.name}")
    safe.parent.mkdir(parents=True, exist_ok=True)
    tmp = safe.parent / f".{safe.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW, 0o644)
    try:
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "wb") as fh:
            fd = -1
            fh.write(text.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        if safe.is_symlink():
            raise KeyMismatch(f"{field}: symlink destination refused ({safe.name})")
        for prot in forbid_same_as:
            if _same_path(prot, safe):
                raise KeyMismatch(f"{field}: refusing in-place overwrite of {prot.name}")
        os.replace(tmp, safe)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return safe


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decode")
    d.add_argument("key", type=Path)
    d.add_argument("answers", type=Path)
    d.add_argument("--prior", type=Path, action="append", default=[], help="an earlier sitting's answers file")
    d.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    a.key = find_key(a.key)
    try:
        protected: list[Path] = [a.key, a.answers, *a.prior]
        out = decode(
            _read_json_safe(a.key, field="key"),
            _read_json_safe(a.answers, field="answers"),
            [_read_json_safe(p, field="prior") for p in a.prior],
        )
        text = json.dumps(out, indent=1, allow_nan=False)
        if a.out is not None:
            _write_text_atomic(a.out, text + "\n", field="out", forbid_same_as=protected)
    except (KeyMismatch, ValueError, TypeError, OSError) as err:
        print(f"refused: {err}", file=sys.stderr)
        return 2
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
