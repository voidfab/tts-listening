"""The arena's set generator: balanced incomplete blocks of pairs and rank-4 sets over a manifest of candidate clips.

A candidate (an *entrant*) is one way of saying things: a voice with a prompt row, a voice with a written
instruction, a checkpoint. It has one clip per line it read. A *trial* plays two (a pair) or four (a rank set)
entrants reading the SAME line, so the listener compares the voices and never the sentences.

The design is greedy and seeded, so the same manifest and seed always give the same sets:

- every entrant appears about equally often (appearances differ by at most one where the lines allow it);
- two entrants meet as rarely as possible before any pair meets twice (concurrence is spread, the "balanced
  incomplete block" property, approximated);
- the line a trial reads is the one its members have read least;
- each entrant's display slots (A/B, or A/B/C/D) are balanced, then the slot order is chosen at random among ties;
- a few trials are repeated later with the order reversed: the consistency check;
- one call is left free for the repeat `arena.py page` adds to a sitting, so its page stays within the same 12;
- trials are shuffled into sittings of at most 12 calls (longer ones tire a listener), and a repeat always lands
  in a later sitting than its original when there is more than one sitting.

Standard library only.
"""

from __future__ import annotations

import errno
import itertools
import json
import os
import random
import stat
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

MANIFEST_SCHEMA = "voice-tune-arena-manifest/1"
SETS_SCHEMA = "voice-tune-arena-sets/1"
MAX_PER_SITTING = 12
DEFAULT_MAX_LISTENS = 36
MAX_JSON_BYTES = 16 * 1024 * 1024
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
DEFAULT_QUESTION_PAIR = "Which one would you rather hear the assistant say this in?"
DEFAULT_QUESTION_RANK = "Rank these by which you would rather hear the assistant say this in, best first."
DEFAULT_PURPOSE = (
    "Pick the reading you would rather have as the assistant's everyday voice for this line: clear, natural, well "
    "paced, pleasant to hear again tomorrow. This is not about which one sounds more like a mood or a character. "
    "Play every clip first; the answer unlocks once each was heard. Same is allowed in a pair. The page never "
    "says which voice is which."
)


class DesignError(ValueError):
    """The manifest cannot produce the asked-for design."""


def _reject_nonfinite(token: str) -> Any:
    raise DesignError(f"non-finite JSON constant refused: {token!r}")


def _guard_path_syntax(path: Path | str, field: str) -> Path:
    raw = os.fspath(path)
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw or any(ord(ch) < 0x20 for ch in raw):
        raise DesignError(f"{field}: invalid path")
    p = Path(raw)
    if ".." in PurePosixPath(raw.replace("\\", "/")).parts or ".." in p.parts:
        raise DesignError(f"{field}: path traversal ('..') refused")
    if p.is_symlink():
        raise DesignError(f"{field}: symlink refused ({p.name})")
    anchor = Path(p.anchor) if p.anchor else None
    for anc in p.parents:
        if (anchor is not None and (anc == anchor or anc.parent == anchor)) or anc == Path("."):
            continue
        if anc.is_symlink():
            raise DesignError(f"{field}: symlink ancestor refused ({anc.name})")
    return p


def _read_json_safe(path: Path, *, field: str) -> dict[str, Any]:
    safe = _guard_path_syntax(path, field)
    try:
        fd = os.open(safe, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise DesignError(f"{field}: symlink refused ({safe.name})") from None
        raise DesignError(f"{field}: cannot open {safe.name}: {exc.strerror or exc}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise DesignError(f"{field}: expected regular file ({safe.name})")
        if st.st_size > MAX_JSON_BYTES:
            raise DesignError(f"{field}: file exceeds {MAX_JSON_BYTES} byte limit")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(MAX_JSON_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > MAX_JSON_BYTES:
        raise DesignError(f"{field}: file exceeds {MAX_JSON_BYTES} byte limit")
    try:
        doc = json.loads(raw.decode("utf-8"), parse_constant=_reject_nonfinite)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DesignError(f"{field}: invalid JSON ({exc})") from None
    if not isinstance(doc, dict):
        raise DesignError(f"{field}: expected JSON object")
    return doc


def load_manifest(path: Path) -> dict:
    """Read a manifest and resolve each clip's path against the manifest's own folder."""
    safe = _guard_path_syntax(Path(path), "manifest")
    m = _read_json_safe(safe, field="manifest")
    if m.get("schema") != MANIFEST_SCHEMA:
        raise DesignError(f"{safe}: schema {m.get('schema')!r}, want {MANIFEST_SCHEMA!r}")
    entrants = m.get("entrants")
    clips = m.get("clips")
    if not isinstance(entrants, list) or not all(isinstance(e, dict) and isinstance(e.get("id"), str) and e["id"] for e in entrants):
        raise DesignError("manifest entrants must be a list of objects with non-empty string id")
    if not isinstance(clips, list) or not all(isinstance(c, dict) for c in clips):
        raise DesignError("manifest clips must be a list of objects")
    ids = [e["id"] for e in entrants]
    if len(ids) != len(set(ids)):
        raise DesignError("duplicate entrant id")
    known = set(ids)
    for c in clips:
        if c.get("entrant") not in known:
            raise DesignError(f"clip for unknown entrant {c.get('entrant')!r}")
        raw_clip = c.get("path")
        if not isinstance(raw_clip, str) or not raw_clip.strip():
            raise DesignError("clip path must be a non-empty string")
        p = _guard_path_syntax(raw_clip, "clip path")
        cand = p if p.is_absolute() else (safe.parent / p)
        _guard_path_syntax(cand, "clip path")
        c["path"] = str(p if p.is_absolute() else cand.resolve())
    return m


def _clips_by_entrant(manifest: dict) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for c in manifest["clips"]:
        out[c["entrant"]][str(c["line"])] = c
    return out


def _pools(manifest: dict) -> dict[str, list[str]]:
    pools: dict[str, list[str]] = defaultdict(list)
    for e in manifest["entrants"]:
        pools[str(e.get("pool", "all"))].append(e["id"])
    return dict(pools)


class _Book:
    """The running counts the greedy design balances."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.seen: Counter = Counter()  # entrant -> appearances
        self.meet: Counter = Counter()  # frozenset({a, b}) -> times compared
        self.line_use: Counter = Counter()  # (entrant, line) -> times heard
        self.slot: Counter = Counter()  # (entrant, slot) -> times shown there

    def add(self, members: list[str], line: str) -> None:
        for a in members:
            self.seen[a] += 1
            self.line_use[(a, line)] += 1
        for a, b in itertools.combinations(members, 2):
            self.meet[frozenset((a, b))] += 1

    def pick_line(self, members: list[str], clips: dict[str, dict[str, dict]]) -> str | None:
        shared = set.intersection(*(set(clips[a]) for a in members))
        if not shared:
            return None
        lines = sorted(
            shared,
            key=lambda ln: (
                sum(self.line_use[(a, ln)] for a in members),
                self.rng.random(),
            ),
        )
        return lines[0]

    def order(self, members: list[str], kind: str) -> list[str]:
        """The display order whose slots each member has used least; a random one among ties."""
        best, best_cost = [], None
        for perm in itertools.permutations(members):
            cost = sum(self.slot[(a, kind, i)] for i, a in enumerate(perm))
            if best_cost is None or cost < best_cost:
                best, best_cost = [list(perm)], cost
            elif cost == best_cost:
                best.append(list(perm))
        chosen = self.rng.choice(best)
        for i, a in enumerate(chosen):
            self.slot[(a, kind, i)] += 1
        return chosen


def _least(book: _Book, pool: list[str], start: Counter) -> int:
    """The fewest appearances any pool member has gained since `start`."""
    return min(book.seen[a] - start[a] for a in pool)


def _grow(
    book: _Book,
    pool: list[str],
    size: int,
    clips: dict[str, dict[str, dict]],
    start: Counter,
    per: int,
) -> list[str] | None:
    """One block: the least-seen entrant, then partners that still need appearances, have met the block least and
    share a line with it."""
    first = sorted(pool, key=lambda a: (book.seen[a], book.rng.random()))
    for seed in first:
        block = [seed]
        while len(block) < size:
            lines_now = set.intersection(*(set(clips[a]) for a in block))
            cands = [b for b in pool if b not in block and lines_now & set(clips[b])]
            if not cands:
                break
            cands.sort(
                key=lambda b: (
                    book.seen[b] - start[b] >= per,  # entrants still short of their quota first
                    sum(book.meet[frozenset((a, b))] for a in block),
                    book.seen[b],
                    book.rng.random(),
                )
            )
            block.append(cands[0])
        if len(block) == size:
            return block
    return None


def generate(
    manifest: dict,
    *,
    pairs_per_entrant: int = 4,
    ranks_per_entrant: int = 2,
    rank_size: int = 4,
    repeats: int = 2,
    seed: int = 1,
    per_sitting: int = MAX_PER_SITTING,
    max_listens: int | None = DEFAULT_MAX_LISTENS,
    repeat_catch: bool = True,
) -> dict:
    """The sets file (schema voice-tune-arena-sets/1) for a loaded manifest. `repeat_catch`: leave every sitting room
    for the repeated pair `arena.py page` adds; a design that has the room already is the same either way."""
    if per_sitting < 1 or per_sitting > MAX_PER_SITTING:
        raise DesignError(f"per_sitting must be 1..{MAX_PER_SITTING}")
    if max_listens is not None and max_listens < 1:
        raise DesignError("max_listens must be >= 1")
    if rank_size < 3:
        raise DesignError("a rank set holds at least 3 clips (2 is a pair)")
    rng = random.Random(seed)
    clips = _clips_by_entrant(manifest)
    book = _Book(rng)
    trials: list[dict] = []

    def emit(kind: str, members: list[str], line: str) -> None:
        order = book.order(members, kind)
        trials.append(
            {
                "kind": kind,
                "line": line,
                "text": clips[order[0]][line].get("text", ""),
                "entrants": order,
                "clips": [clips[a][line]["path"] for a in order],
            }
        )

    for pool_name, pool in sorted(_pools(manifest).items()):
        pool = [a for a in pool if clips.get(a)]
        if len(pool) < 2:
            continue
        for kind, size, per in (
            ("pair", 2, pairs_per_entrant),
            ("rank", rank_size, ranks_per_entrant),
        ):
            if per <= 0 or len(pool) < size:
                continue
            start = Counter({a: book.seen[a] for a in pool})
            budget = 3 * -(-len(pool) * per // size)  # ceil(k * per / size) blocks, with room for the greedy's slack

            while _least(book, pool, start) < per and budget > 0:
                budget -= 1
                block = _grow(book, pool, size, clips, start, per)
                if block is None:
                    break
                line = book.pick_line(block, clips)
                if line is None:  # cannot happen: _grow keeps a shared line
                    break
                book.add(block, line)
                emit(kind, block, line)
            if _least(book, pool, start) < per:
                raise DesignError(
                    f"pool {pool_name}: {kind} design reached only {_least(book, pool, start)} of {per} per entrant (lines?)"
                )

    if not trials:
        raise DesignError("no trial could be built (fewer than two entrants share a line)")
    max_trial_clips = max(len(t["clips"]) for t in trials)
    if max_listens is not None and max_listens < max_trial_clips:
        raise DesignError(f"max_listens ({max_listens}) is smaller than a trial's {max_trial_clips} clips")
    rng.shuffle(trials)
    for i, t in enumerate(trials, 1):
        t["id"] = f"o{i:03d}"
    state = rng.getstate()
    sittings = _place(trials, repeats, per_sitting, rng, max_listens=max_listens)
    if repeat_catch and any(_no_room_for_repeat(s, max_listens) for s in sittings):
        rng.setstate(state)
        listens = None if max_listens is None else max(max_trial_clips, max_listens - 2)
        sittings = _place(trials, repeats, min(per_sitting, MAX_PER_SITTING - 1), rng, max_listens=listens)
    ordered = [t for s in sittings for t in s]
    renum = {
        t["id"]: f"t{i:03d}" for i, t in enumerate(ordered, 1)
    }  # one id sequence: a repeat is not marked on the page
    for si, s in enumerate(sittings, 1):
        for t in s:
            t["sitting"] = si
    for t in ordered:
        t["id"] = renum[t["id"]]
        if t.get("repeat_of"):
            t["repeat_of"] = renum[t["repeat_of"]]
    n_sit = len(sittings)
    reps = [t for t in ordered if t.get("repeat_of")]
    bal = balance(ordered)
    bal["calls_per_sitting"] = [len(s) for s in sittings]
    bal["listens_per_sitting"] = [sum(len(t["clips"]) for t in s) for s in sittings]
    return {
        "schema": SETS_SCHEMA,
        "name": manifest.get("name", "arena"),
        "question_pair": manifest.get("question_pair", DEFAULT_QUESTION_PAIR),
        "question_rank": manifest.get("question_rank", DEFAULT_QUESTION_RANK),
        "purpose": manifest.get("purpose", DEFAULT_PURPOSE),
        "seed": seed,
        "params": {
            "pairs_per_entrant": pairs_per_entrant,
            "ranks_per_entrant": ranks_per_entrant,
            "rank_size": rank_size,
            "repeats": len(reps),
            "per_sitting": per_sitting,
            "max_listens": max_listens,
        },
        "entrants": manifest["entrants"],
        "sittings": n_sit,
        "balance": bal,
        "trials": ordered,
    }


def _listens(sitting: list[dict]) -> int:
    return sum(len(t["clips"]) for t in sitting)


def _no_room_for_repeat(sitting: list[dict], max_listens: int | None) -> bool:
    """Whether the pair `arena.py page` repeats would push this sitting past 12 calls or `max_listens`. A sitting with
    no pair, or with a pair's repeat already in it, gets none."""
    ids = {t["id"] for t in sitting}
    pairs = [t for t in sitting if t["kind"] == "pair"]
    if not pairs or any(t.get("repeat_of") in ids for t in pairs):
        return False
    return len(sitting) >= MAX_PER_SITTING or (max_listens is not None and _listens(sitting) + 2 > max_listens)


def _twin(t: dict, j: int) -> dict:
    r = dict(t, id=f"r{j:03d}", repeat_of=t["id"])
    r["entrants"], r["clips"] = list(reversed(t["entrants"])), list(reversed(t["clips"]))
    return r


def _place_classic(trials: list[dict], repeats: int, per_sitting: int, rng: random.Random) -> list[list[dict]]:
    total = len(trials) + repeats
    n_sit = max(1, -(-total // per_sitting))
    want = [total // n_sit + (i < total % n_sit) for i in range(n_sit)]
    slots = [0] * n_sit
    left, i = repeats if n_sit > 1 else 0, n_sit - 1
    while left and n_sit > 1:
        if slots[i] < want[i]:
            slots[i] += 1
            left -= 1
        i = i - 1 if i > 1 else n_sit - 1
    sittings, at = [], 0
    for n, r in zip(want, slots):
        k = n - r if n_sit > 1 else len(trials)
        sittings.append(list(trials[at : at + k]))
        at += k
    used: set[str] = set()
    j = 0
    if n_sit == 1:
        s = sittings[0]
        for t in rng.sample(s[: max(0, len(s) - 4)], min(repeats, max(0, len(s) - 4))):
            j += 1
            used.add(t["id"])
            lo = s.index(t) + 4
            s.insert(rng.randint(min(lo, len(s)), len(s)), _twin(t, j))
        return sittings
    for si in range(1, n_sit):
        for _ in range(slots[si]):
            pool = [t for s in sittings[:si] for t in s if not t.get("repeat_of") and t["id"] not in used]
            if not pool:
                break
            j += 1
            chosen = rng.choice(pool)
            used.add(chosen["id"])
            s = sittings[si]
            s.insert(rng.randint(0, len(s)), _twin(chosen, j))
    return sittings


def _place(
    trials: list[dict],
    repeats: int,
    per_sitting: int,
    rng: random.Random,
    *,
    max_listens: int | None = DEFAULT_MAX_LISTENS,
) -> list[list[dict]]:
    """Sittings of at most per_sitting calls and max_listens clip listens, evenly loaded; each repeat (the order
    reversed) sits in a later sitting than its original, or, with one sitting, at least four calls after it."""
    state = rng.getstate()
    classic = _place_classic(trials, repeats, per_sitting, rng)
    if max_listens is None or all(len(s) <= per_sitting and _listens(s) <= max_listens for s in classic):
        return classic

    min_clip = min(len(t["clips"]) for t in trials)
    avg_clip = sum(len(t["clips"]) for t in trials) / len(trials)
    n_by_calls = max(1, -(-(len(trials) + repeats) // per_sitting))
    n_by_listens = max(1, -(-(sum(len(t["clips"]) for t in trials) + repeats * min_clip) // max_listens))
    n_sit = max(n_by_calls, n_by_listens, 2)

    while True:
        rng.setstate(state)
        slots = [0] * n_sit
        left, idx = repeats, n_sit - 1
        while left:
            if slots[idx] < per_sitting:
                slots[idx] += 1
                left -= 1
            else:
                if all(slots[k] >= per_sitting for k in range(1, n_sit)):
                    break
            idx = idx - 1 if idx > 1 else n_sit - 1
        if left > 0:
            n_sit += 1
            continue

        sittings: list[list[dict]] = [[] for _ in range(n_sit)]
        ok = True
        for t in trials:
            c = len(t["clips"])
            cands = [
                si
                for si in range(n_sit)
                if len(sittings[si]) + slots[si] < per_sitting
                and _listens(sittings[si]) + c + slots[si] * min_clip <= max_listens
            ]
            if not cands:
                ok = False
                break
            best = min(
                cands,
                key=lambda si: (
                    _listens(sittings[si]) + slots[si] * avg_clip,
                    len(sittings[si]) + slots[si],
                    si,
                ),
            )
            sittings[best].append(t)
        if not ok:
            n_sit += 1
            continue

        used: set[str] = set()
        j = 0
        for si in range(1, n_sit):
            for _ in range(slots[si]):
                avail = [t for s in sittings[:si] for t in s if not t.get("repeat_of") and t["id"] not in used]
                if not avail:
                    break
                fit_pool = [t for t in avail if _listens(sittings[si]) + len(t["clips"]) <= max_listens]
                if not fit_pool:
                    ok = False
                    break
                j += 1
                chosen = rng.choice(fit_pool)
                used.add(chosen["id"])
                s = sittings[si]
                s.insert(rng.randint(0, len(s)), _twin(chosen, j))
            if not ok:
                break
        if ok and all(len(s) <= per_sitting and _listens(s) <= max_listens for s in sittings):
            return [s for s in sittings if s]
        n_sit += 1


def balance(trials: list[dict]) -> dict:
    """The design's balance, over the trials that are not repeats. `slot_spread` is the fewest and the most times any
    entrant had any slot of a kind it was in; a slot it never had counts as 0."""
    seen: Counter = Counter()
    meet: Counter = Counter()
    slot: dict[str, Counter] = defaultdict(Counter)
    for t in trials:
        if t.get("repeat_of"):
            continue
        for i, a in enumerate(t["entrants"]):
            seen[a] += 1
            slot[t["kind"]][(a, i)] += 1
        for a, b in itertools.combinations(t["entrants"], 2):
            meet[frozenset((a, b))] += 1
    by_kind = Counter(t["kind"] for t in trials if not t.get("repeat_of"))
    return {
        "trials": dict(by_kind),
        "repeats": sum(1 for t in trials if t.get("repeat_of")),
        "appearances": [min(seen.values()), max(seen.values())] if seen else [0, 0],
        "concurrence": [min(meet.values()), max(meet.values())] if meet else [0, 0],
        "pairs_met": len(meet),
        "slot_spread": {
            k: [min(n), max(n)]
            for k, c in slot.items()
            for n in [[c[(a, i)] for a in {a for a, _ in c} for i in range(1 + max(i for _, i in c))]]
        },
    }
