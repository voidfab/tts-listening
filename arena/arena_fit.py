"""The arena's statistics: Bradley-Terry over pairs, Plackett-Luce over rankings, bootstrap intervals, a stopping rule,
position bias and repeat consistency.

One model covers both trial kinds. A ranking of k clips is k-1 *stages* (the best of all k, then the best of the
rest, ...); a pair is a ranking of two, so Bradley-Terry is Plackett-Luce with k = 2. A tie in a pair is two half-
weight stages, one each way (the "half a win each" convention; it keeps the likelihood a PL one). A partial ranking
(only the top m chosen) keeps its m stages and says nothing about the order of the rest.

The fit is Hunter's MM algorithm (Hunter 2004, "MM algorithms for generalized Bradley-Terry models", Ann. Statist.
32(1)) with a weak prior: every entrant also has one win and one loss, at weight `prior`, against a fixed anchor of
strength 1. The prior keeps an entrant that never won (or never lost) finite and pulls nothing else; it is the
Bayesian gamma prior in Caron and Doucet (2012). Strengths are reported as log-strength, centered to mean 0.

Intervals are a trial-level bootstrap: resample the trials with replacement, refit, take percentiles. P(best) is the
share of resamples in which an entrant has the highest strength.

The stopping rule: the top entrant is *separated* when P(best) >= stop_p (0.95 by default) and every entrant has been
judged at least min_judged times. Until then `suggest` names the rivals the next sitting should put against the top
(each entrant whose P(best) is at least 0.05, or whose interval overlaps the top's).

numpy only.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

STOP_P = 0.95
MIN_JUDGED = 3


# ---------------------------------------------------------------- answers to stages


def unheard(answer: dict) -> bool:
    """The page exports every call; one whose clips were not all played carries `heard: false` and is no answer."""
    return answer.get("heard") is False


def not_used(sets: dict, answers: list[dict]) -> dict[str, int]:
    """How many answers the fit leaves out, by reason: `not_in_sets` (the repeat `arena.py page` adds to a sitting is
    in that page's key only: `arena_key.py decode` reads it), `unheard`, `anything_else_wrong`, `rank_same` (a rank
    set answered Same) and `rank_unmarked`."""
    trials = {t["id"]: t for t in sets["trials"]}
    why: Counter = Counter()
    for a in answers:
        t = trials.get(a["trial"])
        if t is None:
            why["not_in_sets"] += 1
        elif unheard(a):
            why["unheard"] += 1
        elif t["kind"] == "pair":
            why["anything_else_wrong"] += a.get("answer") == "anything_else_wrong" or bool(a.get("anything_else_wrong"))
        elif not a.get("order"):
            why["rank_same" if a.get("same") else "rank_unmarked"] += 1
    return {"total": sum(why.values()), **{k: n for k, n in sorted(why.items()) if n}}


def stages_of(trial: dict, answer: dict) -> list[tuple[int, list[int], float]]:
    """(winner index, choice-set indices, weight) for one answered trial; indices are display slots."""
    k = len(trial["entrants"])
    if trial["kind"] == "pair":
        if answer.get("answer") == "anything_else_wrong" or answer.get("anything_else_wrong"):
            return []
        a = int(answer.get("answer") or 0) if answer.get("marked", True) else 0
        if a < 0:
            return [(0, [0, 1], 1.0)]
        if a > 0:
            return [(1, [0, 1], 1.0)]
        return [(0, [0, 1], 0.5), (1, [0, 1], 0.5)]
    order = [int(i) for i in (answer.get("order") or [])]
    if len(order) != len(set(order)) or any(i < 0 or i >= k for i in order):
        raise ValueError(f"trial {trial['id']}: bad order {order}")
    if len(order) == k - 1:
        order.append(next(i for i in range(k) if i not in order))
    left = list(range(k))
    out = []
    for w in order[: k - 1]:
        out.append((w, list(left), 1.0))
        left.remove(w)
    return out


def observations(sets: dict, answers: list[dict], kinds: tuple[str, ...] = ("pair", "rank")) -> list[dict]:
    """Every answered trial as entrant-level stages; an unmarked pair is a tie (the listener's rule), an unmarked rank and an unheard
    call are skipped."""
    trials = {t["id"]: t for t in sets["trials"]}
    out = []
    for a in answers:
        t = trials.get(a["trial"])
        if t is None or t["kind"] not in kinds or unheard(a):
            continue
        if t["kind"] == "rank" and not a.get("order"):
            continue
        st = [(t["entrants"][w], [t["entrants"][i] for i in s], wt) for w, s, wt in stages_of(t, a)]
        if not st:
            continue
        out.append(
            {
                "trial": t["id"],
                "kind": t["kind"],
                "repeat_of": t.get("repeat_of"),
                "stages": st,
            }
        )
    return out


# ---------------------------------------------------------------- the fit


def _arrays(obs: list[dict], ids: list[str]):
    ix = {a: i for i, a in enumerate(ids)}
    rows, wins, wts = [], [], []
    for o in obs:
        for w, s, wt in o["stages"]:
            m = np.zeros(len(ids))
            m[[ix[x] for x in s]] = 1.0
            rows.append(m)
            wins.append(ix[w])
            wts.append(wt)
    if not rows:
        return np.zeros((0, len(ids))), np.zeros(0, dtype=int), np.zeros(0)
    return np.array(rows), np.array(wins, dtype=int), np.array(wts)


def fit_pl(
    obs: list[dict],
    ids: list[str],
    prior: float = 0.5,
    iters: int = 2000,
    tol: float = 1e-10,
) -> np.ndarray:
    """Centered log-strengths (mean 0) for `ids` by MM, with the anchor prior."""
    m, wins, wts = _arrays(obs, ids)
    return _mm(m, wins, wts, len(ids), prior, iters, tol)


def _mm(m, wins, wts, k, prior, iters, tol) -> np.ndarray:
    w_count = np.bincount(wins, weights=wts, minlength=k) + prior if len(wins) else np.full(k, prior)
    g = np.ones(k)
    for _ in range(iters):
        if len(wins):
            denom = m @ g
            per = (wts / denom) @ m
        else:
            per = np.zeros(k)
        new = w_count / (per + 2 * prior / (g + 1.0))
        new /= np.exp(np.mean(np.log(new)))  # the scale is free; keep the geometric mean at 1
        if np.max(np.abs(np.log(new) - np.log(g))) < tol:
            g = new
            break
        g = new
    lg = np.log(g)
    return lg - lg.mean()


def bootstrap(
    obs: list[dict], ids: list[str], b: int = 1000, seed: int = 1, prior: float = 0.5
) -> dict[str, np.ndarray]:
    """Trial-level resampling: the B x K log-strength draws and each entrant's P(best)."""
    rng = np.random.default_rng(seed)
    per_trial = [_arrays([o], ids) for o in obs]
    k = len(ids)
    draws = np.zeros((b, k))
    for r in range(b):
        pick = rng.integers(0, len(obs), len(obs)) if obs else []
        parts = [per_trial[i] for i in pick]
        if parts:
            m = np.vstack([p[0] for p in parts])
            wins = np.concatenate([p[1] for p in parts])
            wts = np.concatenate([p[2] for p in parts])
        else:
            m, wins, wts = np.zeros((0, k)), np.zeros(0, dtype=int), np.zeros(0)
        draws[r] = _mm(m, wins, wts, k, prior, 500, 1e-8)
    best = np.bincount(np.argmax(draws, axis=1), minlength=k) / max(b, 1)
    return {"draws": draws, "p_best": best}


def judged(obs: list[dict], ids: list[str]) -> dict[str, int]:
    """How many answered trials each entrant was in."""
    c: Counter = Counter()
    for o in obs:
        members = set()
        for _, s, _ in o["stages"]:
            members.update(s)
        c.update(members)
    return {a: c[a] for a in ids}


def table(
    obs: list[dict],
    ids: list[str],
    b: int = 1000,
    seed: int = 1,
    stop_p: float = STOP_P,
    min_judged: int = MIN_JUDGED,
) -> dict:
    """The ranked table with intervals, P(best), the stopping verdict and the next rivals."""
    if not obs:
        return {"n_trials": 0, "rows": [], "separated": False, "suggest": []}
    est = fit_pl(obs, ids)
    bs = bootstrap(obs, ids, b=b, seed=seed)
    lo, hi = np.percentile(bs["draws"], [2.5, 97.5], axis=0)
    n = judged(obs, ids)
    order = list(np.argsort(-est))
    rows = [
        {
            "entrant": ids[i],
            "rank": r + 1,
            "log_strength": round(float(est[i]), 4),
            "ci95": [round(float(lo[i]), 4), round(float(hi[i]), 4)],
            "p_best": round(float(bs["p_best"][i]), 4),
            "judged": n[ids[i]],
        }
        for r, i in enumerate(order)
    ]
    top = order[0]
    separated = bool(bs["p_best"][top] >= stop_p and min(n.values()) >= min_judged)
    suggest = []
    if not separated:
        for i in order[1:]:
            if bs["p_best"][i] >= 0.05 or hi[i] >= lo[top]:
                suggest.append(ids[i])
    return {
        "n_trials": len(obs),
        "rows": rows,
        "top": ids[top],
        "separated": separated,
        "stop_rule": f"P(best) >= {stop_p} and every entrant judged >= {min_judged}",
        "suggest": suggest,
    }


# ---------------------------------------------------------------- bias and consistency


def binom_two_sided(k: int, n: int, p: float = 0.5) -> float:
    """Exact two-sided binomial p-value (the sum of outcomes no likelier than k)."""
    if n == 0:
        return 1.0
    pmf = [math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(n + 1)]
    return float(min(1.0, sum(x for x in pmf if x <= pmf[k] * (1 + 1e-9))))


def chi2_sf(x: float, df: int) -> float:
    """Upper tail of the chi-square distribution (the regularized upper incomplete gamma Q(df/2, x/2))."""
    if x <= 0:
        return 1.0
    a, z = df / 2.0, x / 2.0
    if z < a + 1:  # series for P, then 1 - P
        term = s = 1.0 / a
        n = a
        for _ in range(500):
            n += 1
            term *= z / n
            s += term
            if term < s * 1e-15:
                break
        return float(max(0.0, 1.0 - s * math.exp(-z + a * math.log(z) - math.lgamma(a))))
    # continued fraction for Q (Lentz)
    b, c, d = z + 1 - a, 1e300, 1.0 / (z + 1 - a)
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return float(math.exp(-z + a * math.log(z) - math.lgamma(a)) * h)


def wilson(k: float, n: float, z: float = 1.96) -> list[float]:
    """Wilson score interval for k successes in n."""
    if n <= 0:
        return [0.0, 1.0]
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, mid - half), 4), round(min(1.0, mid + half), 4)]


def position_bias(sets: dict, answers: list[dict]) -> dict:
    """Pairs: how often the left (A) clip won among decisive answers. Rank sets: where the top pick sat."""
    trials = {t["id"]: t for t in sets["trials"]}
    left = right = tie = other_wrong = 0
    top_slot: Counter = Counter()
    k_rank = 0
    for a in answers:
        t = trials.get(a["trial"])
        if t is None or unheard(a):
            continue
        if t["kind"] == "pair":
            if a.get("answer") == "anything_else_wrong" or a.get("anything_else_wrong"):
                other_wrong += 1
                continue
            v = int(a.get("answer") or 0) if a.get("marked", True) else 0
            left += v < 0
            right += v > 0
            tie += v == 0
        elif a.get("order"):
            top_slot[int(a["order"][0])] += 1
            k_rank = len(t["entrants"])
    out: dict = {}
    n = left + right
    out["pair"] = {
        "left": left,
        "right": right,
        "same": tie,
        **({"anything_else_wrong": other_wrong} if other_wrong else {}),
        "left_share": round(left / n, 4) if n else None,
        "left_share_ci95": wilson(left, n) if n else None,
        "p_two_sided": round(binom_two_sided(left, n), 4),
    }
    if k_rank:
        counts = [top_slot[i] for i in range(k_rank)]
        tot = sum(counts)
        exp = tot / k_rank
        x2 = sum((c - exp) ** 2 / exp for c in counts) if exp else 0.0
        out["rank"] = {
            "top_pick_by_slot": counts,
            "chi2": round(x2, 3),
            "df": k_rank - 1,
            "p": round(chi2_sf(x2, k_rank - 1), 4),
        }
    return out


def _entrant_order(t: dict, a: dict) -> list[str]:
    st = stages_of(t, a)
    seen = [t["entrants"][w] for w, _, _ in st]
    return seen + [x for x in t["entrants"] if x not in seen]


def kendall_tau(x: list[str], y: list[str]) -> float:
    """Kendall's tau-a between two orderings of the same items."""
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


def consistency(sets: dict, answers: list[dict]) -> dict:
    """Each repeated trial against its original: same pair winner (or both same), or the rank orders' Kendall tau."""
    trials = {t["id"]: t for t in sets["trials"]}
    by_trial = {a["trial"]: a for a in answers if not unheard(a)}
    pairs, ranks = [], []
    for t in sets["trials"]:
        o = t.get("repeat_of")
        if not o or t["id"] not in by_trial or o not in by_trial:
            continue
        a1, a2, t1 = by_trial[o], by_trial[t["id"]], trials[o]
        if t["kind"] == "pair":

            def winner(tt, aa):
                if aa.get("answer") == "anything_else_wrong" or aa.get("anything_else_wrong"):
                    return "anything_else_wrong"
                v = int(aa.get("answer") or 0) if aa.get("marked", True) else 0
                return None if v == 0 else tt["entrants"][0 if v < 0 else 1]

            w1, w2 = winner(t1, a1), winner(t, a2)
            pairs.append("agree" if w1 == w2 else ("half" if None in (w1, w2) else "flip"))
        elif a1.get("order") and a2.get("order"):
            x, y = _entrant_order(t1, a1), _entrant_order(t, a2)
            ranks.append({"tau": round(kendall_tau(x, y), 4), "same_top": x[0] == y[0]})
    c = Counter(pairs)
    return {
        "pairs": {
            "n": len(pairs),
            "agree": c["agree"],
            "half": c["half"],
            "flip": c["flip"],
        },
        "ranks": {
            "n": len(ranks),
            "mean_tau": round(sum(r["tau"] for r in ranks) / len(ranks), 4) if ranks else None,
            "same_top": sum(r["same_top"] for r in ranks),
        },
    }


# ---------------------------------------------------------------- a synthetic listener


def simulate(
    sets: dict,
    strengths: dict[str, float],
    *,
    seed: int = 1,
    tie_margin: float = 0.0,
    left_bias: float = 0.0,
    sittings: set[int] | None = None,
) -> list[dict]:
    """Answers from a hidden Plackett-Luce listener with log-strengths `strengths`.

    tie_margin: a pair whose two win probabilities differ by less than this is answered same (0).
    left_bias: added to the A slot's log-strength in every trial (a position bias to detect).
    """
    rng = np.random.default_rng(seed)
    out = []
    for t in sets["trials"]:
        if sittings and t["sitting"] not in sittings:
            continue
        s = np.array([strengths[a] for a in t["entrants"]], dtype=float)
        s[0] += left_bias
        g = np.exp(s)
        if t["kind"] == "pair":
            p_left = g[0] / g.sum()
            if abs(2 * p_left - 1) < tie_margin:
                v = 0
            else:
                v = -1 if rng.random() < p_left else 1
            out.append({"trial": t["id"], "kind": "pair", "answer": v, "marked": True})
        else:
            left, order = list(range(len(g))), []
            while len(left) > 1:
                w = g[left] / g[left].sum()
                pick = left[int(rng.choice(len(left), p=w))]
                order.append(pick)
                left.remove(pick)
            out.append({"trial": t["id"], "kind": "rank", "order": order, "marked": True})
    return out
