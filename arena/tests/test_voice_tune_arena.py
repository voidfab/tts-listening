"""The arena: the design is balanced and blind, the fit recovers a planted order, the checks see what was planted."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import wave
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import arena_design as design  # noqa: E402
import arena_fit as fit  # noqa: E402
import arena_level as level  # noqa: E402

import arena  # noqa: E402


def manifest(n: int = 8, lines: int = 4, pool=None) -> dict:
    ents = [{"id": f"e{i}", "label": f"entrant {i}", **({"pool": pool(i)} if pool else {})} for i in range(n)]
    clips = [
        {
            "entrant": f"e{i}",
            "line": ln,
            "text": f"line {ln}",
            "path": f"/clips/e{i}-l{ln}.wav",
        }
        for i in range(n)
        for ln in range(lines)
    ]
    return {
        "schema": design.MANIFEST_SCHEMA,
        "name": "t",
        "entrants": ents,
        "clips": clips,
    }


def test_design_is_balanced_and_same_line():
    sets = design.generate(manifest(), pairs_per_entrant=4, ranks_per_entrant=2, repeats=2, seed=3)
    b = sets["balance"]
    assert b["appearances"][1] - b["appearances"][0] <= 2
    assert b["trials"]["pair"] >= 16 and b["trials"]["rank"] >= 4
    for t in sets["trials"]:
        assert len(set(t["entrants"])) == len(t["entrants"])
        assert all(f"-l{t['line']}.wav" in c for c in t["clips"]), "every clip in a trial reads the same line"
        assert all(c.startswith(f"/clips/{e}-") for c, e in zip(t["clips"], t["entrants"]))
    assert (
        max(len(t) for t in [[x for x in sets["trials"] if x["sitting"] == s] for s in range(1, sets["sittings"] + 1)])
        <= 12
    )


def test_pairs_spread_before_meeting_twice():
    # 6 entrants, 5 pairs each = 15 pairs = every pair exactly once
    sets = design.generate(manifest(6), pairs_per_entrant=5, ranks_per_entrant=0, repeats=0, seed=1)
    met = [frozenset(t["entrants"]) for t in sets["trials"]]
    assert len(met) == 15 and len(set(met)) == 15
    left = {f"e{i}": 0 for i in range(6)}
    for t in sets["trials"]:
        left[t["entrants"][0]] += 1
    assert max(left.values()) - min(left.values()) <= 1, "A/B slots are balanced per entrant"


def test_repeats_are_reversed_later_and_unmarked():
    sets = design.generate(manifest(), pairs_per_entrant=4, ranks_per_entrant=2, repeats=3, seed=5)
    by_id = {t["id"]: t for t in sets["trials"]}
    reps = [t for t in sets["trials"] if t.get("repeat_of")]
    assert len(reps) == 3
    for r in reps:
        o = by_id[r["repeat_of"]]
        assert r["entrants"] == list(reversed(o["entrants"]))
        assert r["sitting"] > o["sitting"]
        assert r["id"].startswith("t"), "a repeat's id looks like any other trial's"


def test_pools_never_mix():
    sets = design.generate(
        manifest(8, pool=lambda i: "x" if i < 4 else "y"),
        pairs_per_entrant=3,
        ranks_per_entrant=1,
        repeats=0,
    )
    for t in sets["trials"]:
        assert len({int(e[1:]) < 4 for e in t["entrants"]}) == 1


def test_slot_spread_counts_the_slots_an_entrant_never_had():
    trials = [{"kind": "pair", "entrants": ["a", "b"]}, {"kind": "pair", "entrants": ["a", "c"]}]
    assert design.balance(trials)["slot_spread"] == {"pair": [0, 2]}, "a was never on the right"


def test_generate_leaves_room_for_the_repeat_page_adds(tmp_path, capsys):
    """11 entrants, 4 pairs each and 2 repeats fill two sittings to 12; `page` then added a 13th call and refused."""
    m = arena.demo(tmp_path / "demo", entrants=11, lines=3)
    sets_p = tmp_path / "sets.json"
    assert arena.main(["generate", str(m), "--out", str(sets_p), "--ranks", "0"]) == 0
    assert arena.main(["page", str(sets_p), "--out-dir", str(tmp_path / "pages")]) == 0
    pages = [Path(p) for p in capsys.readouterr().out.splitlines() if p.endswith(".html")]
    assert pages and all(json.loads(arena.key_path_for(p).read_text())["budget"]["calls"] <= 12 for p in pages)
    # two arms, 12 pairs: one full page without the page's repeat, when both commands are told so
    two = arena.demo(tmp_path / "two", entrants=2, lines=12)
    args = ["generate", str(two), "--out", str(sets_p), "--pairs", "12", "--ranks", "0", "--repeats", "0"]
    assert arena.main([*args, "--no-repeat-catch"]) == 0
    assert json.loads(sets_p.read_text())["sittings"] == 1
    assert arena.main(["page", str(sets_p), "--out-dir", str(tmp_path / "one"), "--no-repeat-catch"]) == 0


def test_a_design_with_room_already_is_not_changed_by_the_reserved_call():
    m = manifest(6, 3)
    a = design.generate(m, pairs_per_entrant=4, ranks_per_entrant=2, seed=1)
    assert max(a["balance"]["calls_per_sitting"]) < 12
    assert a == design.generate(m, pairs_per_entrant=4, ranks_per_entrant=2, seed=1, repeat_catch=False)


def test_an_over_budget_page_names_the_flags_that_help(tmp_path):
    m = design.load_manifest(arena.demo(tmp_path / "demo", entrants=2, lines=12))
    full = design.generate(m, pairs_per_entrant=12, ranks_per_entrant=0, repeats=0, repeat_catch=False)
    with pytest.raises(SystemExit) as e:
        arena.build_pages(full, tmp_path / "pages")
    msg = str(e.value)
    assert "--no-repeat-catch" in msg and "--max-calls 13" in msg and "--trim-budget" in msg
    assert "--max-listens" not in msg, "26 listens fit: raising that cap changes nothing"
    with pytest.raises(SystemExit) as e:
        arena.build_pages(full, tmp_path / "pages", max_listens=20, max_calls=20, repeat_catch=False)
    msg = str(e.value)
    assert "--max-listens 24" in msg and "--max-calls" not in msg and "--no-repeat-catch" not in msg


def test_the_key_is_never_written_into_the_folder_a_listener_gets(tmp_path, capsys):
    m = arena.demo(tmp_path / "demo", entrants=4, lines=2)
    sets_p, pages = tmp_path / "sets.json", tmp_path / "pages"
    assert arena.main(["generate", str(m), "--out", str(sets_p), "--pairs", "2", "--ranks", "0"]) == 0
    assert arena.main(["page", str(sets_p), "--out-dir", str(pages)]) == 0
    assert "pages-keys" in capsys.readouterr().err, "the command says where the keys went"
    assert not list(pages.rglob("*key*"))
    key = tmp_path / "pages-keys" / "demo-arena-s1.key.json"
    assert key.is_file() and arena.key_path_for(pages / "demo-arena-s1.html") == key
    doc = json.loads(key.read_text())
    ans = tmp_path / "ans.json"
    ans.write_text(json.dumps({"schema": arena.ANSWERS_SCHEMA, "name": doc["name"], "sitting": 1,
                               "answers": [_row(t["trial"], answer=-1, marked=True) for t in doc["trials"]]}))
    # the place it used to be still decodes, and so does a key that is still there
    beside = pages / key.name
    assert arena.key_mod.main(["decode", str(beside), str(ans)]) == 0
    beside.write_bytes(key.read_bytes())
    key.rename(tmp_path / "moved.json")
    assert arena.key_path_for(pages / "demo-arena-s1.html") == beside
    assert arena.key_mod.main(["decode", str(key), str(ans)]) == 0
    capsys.readouterr()
    assert arena.main(["page", str(sets_p), "--out-dir", str(pages)]) == 0
    assert "demo-arena-s1.key.json" in capsys.readouterr().err, "an older key left in the folder is named"


def test_design_is_seeded():
    m = manifest()
    assert design.generate(m, seed=9) == design.generate(m, seed=9)
    assert design.generate(m, seed=9)["trials"] != design.generate(m, seed=10)["trials"]


def test_no_shared_line_refuses():
    m = manifest(4, 1)
    for i, c in enumerate(m["clips"]):
        c["line"] = i  # nobody shares a line
    with pytest.raises(design.DesignError):
        design.generate(m)


def test_stages_pair_tie_and_partial_rank():
    pair = {"id": "p", "kind": "pair", "entrants": ["a", "b"]}
    assert fit.stages_of(pair, {"answer": -1}) == [(0, [0, 1], 1.0)]
    assert fit.stages_of(pair, {"answer": 0, "marked": False}) == [
        (0, [0, 1], 0.5),
        (1, [0, 1], 0.5),
    ]
    rank = {"id": "r", "kind": "rank", "entrants": ["a", "b", "c", "d"]}
    assert [w for w, _, _ in fit.stages_of(rank, {"order": [2, 0, 3]})] == [2, 0, 3]
    assert fit.stages_of(rank, {"order": [1]}) == [(1, [0, 1, 2, 3], 1.0)]
    with pytest.raises(ValueError):
        fit.stages_of(rank, {"order": [1, 1]})


def test_a_rank_answered_same_is_left_out_of_the_fit_not_read_as_a_rank():
    sets = {"trials": [{"id": "r", "kind": "rank", "entrants": ["a", "b", "c", "d"]}]}
    assert fit.observations(sets, [{"trial": "r", "kind": "rank", "order": [], "same": True, "marked": True}]) == []


def test_anything_else_wrong_is_left_out_of_bt_fit_and_counted_in_bias():
    sets = {"trials": [{"id": "p1", "kind": "pair", "entrants": ["a", "b"]}]}
    ans = [
        {"trial": "p1", "kind": "pair", "answer": "anything_else_wrong", "marked": True, "anything_else_wrong": True}
    ]
    assert fit.observations(sets, ans) == []
    pb = fit.position_bias(sets, ans)
    assert pb["pair"]["anything_else_wrong"] == 1 and pb["pair"]["left"] == 0 and pb["pair"]["right"] == 0


def _planted(n=8):
    return {f"e{i}": 2.1 - 0.6 * i for i in range(n)}  # e0 best ... e7 worst


@pytest.mark.parametrize("kinds", [("pair",), ("rank",), ("pair", "rank")])
def test_fit_recovers_planted_order(kinds):
    sets = design.generate(manifest(8, 6), pairs_per_entrant=24, ranks_per_entrant=12, repeats=0, seed=2)
    truth = _planted()
    ans = fit.simulate(sets, truth, seed=4)
    ids = [e["id"] for e in sets["entrants"]]
    est = fit.fit_pl(fit.observations(sets, ans, kinds), ids)
    rho = np.corrcoef(np.argsort(np.argsort(est)), np.argsort(np.argsort([truth[i] for i in ids])))[0, 1]
    assert rho > 0.85
    assert ids[int(np.argmax(est))] in ("e0", "e1")


@pytest.mark.parametrize("n,pairs,ranks", [(2, 12, 0), (6, 4, 2), (11, 4, 0), (8, 24, 12)])
def test_the_fit_is_the_peak_of_the_documented_prior(n, pairs, ranks):
    """At the peak, each entrant's wins (its prior win counted) equal the wins its strength expects of its stages and
    of its two prior calls against the anchor. The strengths come back centered, so the anchor's offset is solved for."""
    sets = design.generate(manifest(n, 12), pairs_per_entrant=pairs, ranks_per_entrant=ranks, repeats=2, seed=3)
    ids = [e["id"] for e in sets["entrants"]]
    obs = fit.observations(sets, fit.simulate(sets, {a: 1.5 - 0.4 * i for i, a in enumerate(ids)}, seed=5))
    est, prior = fit.fit_pl(obs, ids), 0.5
    m, wins, wts = fit._arrays(obs, ids)

    def slope(shift: float) -> np.ndarray:
        g = np.exp(est + shift)
        expected = g * ((wts / (m @ g)) @ m) + 2 * prior * g / (1 + g)
        return np.bincount(wins, weights=wts, minlength=n) + prior - expected

    lo, hi = -10.0, 10.0  # the summed slope falls as the shift grows
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if slope(mid).sum() > 0 else (lo, mid)
    assert np.abs(slope(lo)).max() < 1e-6


def test_stop_rule_separates_a_clear_top_and_not_a_flat_field():
    sets = design.generate(manifest(5, 6), pairs_per_entrant=12, ranks_per_entrant=8, repeats=0, seed=2)
    ids = [e["id"] for e in sets["entrants"]]
    clear = {"e0": 3.0, "e1": 0.0, "e2": 0.0, "e3": -0.5, "e4": -1.0}
    tab = fit.table(fit.observations(sets, fit.simulate(sets, clear, seed=1)), ids, b=300)
    assert tab["top"] == "e0" and tab["separated"] and tab["rows"][0]["p_best"] >= 0.95
    flat = {i: 0.0 for i in ids}
    tab = fit.table(fit.observations(sets, fit.simulate(sets, flat, seed=1)), ids, b=300)
    assert not tab["separated"] and tab["suggest"]


def test_position_bias_is_detected_when_planted():
    sets = design.generate(manifest(8, 6), pairs_per_entrant=16, ranks_per_entrant=6, repeats=0, seed=2)
    flat = {f"e{i}": 0.0 for i in range(8)}
    biased = fit.position_bias(sets, fit.simulate(sets, flat, seed=1, left_bias=1.5))
    assert biased["pair"]["left_share"] > 0.65 and biased["pair"]["p_two_sided"] < 0.01
    assert biased["rank"]["p"] < 0.01
    fair = fit.position_bias(sets, fit.simulate(sets, flat, seed=1))
    assert fair["pair"]["p_two_sided"] > 0.01


def test_consistency_reads_repeats_through_the_reversal():
    sets = design.generate(manifest(6, 4), pairs_per_entrant=4, ranks_per_entrant=2, repeats=4, seed=7)
    strong = {f"e{i}": 40.0 - 8.0 * i for i in range(6)}  # a deterministic listener
    c = fit.consistency(sets, fit.simulate(sets, strong, seed=1))
    n = c["pairs"]["n"] + c["ranks"]["n"]
    assert n == 4
    assert c["pairs"]["flip"] == 0
    if c["ranks"]["n"]:
        assert c["ranks"]["mean_tau"] > 0.9


# (x, df) -> the upper tail, from scipy.stats.chi2.sf; the odd and even degrees of freedom a page can reach, and more
CHI2_SF = [
    (0.5, 1, 0.47950012218695337),
    (3.841, 1, 0.05001368376395669),
    (2.0, 2, 0.36787944117144245),
    (1.143, 3, 0.7667051444729499),
    (7.815, 3, 0.04999390297488388),
    (28.667, 3, 2.6308590475636965e-06),
    (120.0, 3, 7.716790355634162e-26),
    (9.0, 4, 0.06109948096033269),
    (0.02, 5, 0.999997012398468),
    (11.07, 5, 0.05000961862240546),
    (40.0, 11, 3.577512452765522e-05),
    (300.0, 40, 1.4955969722726186e-41),
]


def test_chi2_sf_matches_a_fixed_table():
    for x, df, want in CHI2_SF:
        assert fit.chi2_sf(x, df) == pytest.approx(want, rel=1e-10, abs=1e-300), (x, df)
    assert fit.chi2_sf(0.0, 3) == 1.0 and fit.chi2_sf(-1.0, 3) == 1.0 and fit.chi2_sf(1e5, 3) == 0.0
    assert fit.chi2_sf is arena.key_mod.chi2_sf, "one implementation"
    with pytest.raises(ValueError):
        fit.chi2_sf(1.0, 2.5)


def test_chi2_sf_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    for df in range(1, 41):
        for x in (1e-6, 0.01, 0.5, 1.0, 2.0, df - 0.5, df + 2.0, 3.0 * df, 60.0, 300.0):
            assert fit.chi2_sf(x, df) == pytest.approx(float(stats.chi2.sf(x, df)), rel=1e-10), (x, df)


def test_stats_helpers():
    assert fit.binom_two_sided(5, 10) == pytest.approx(1.0)
    assert fit.binom_two_sided(0, 10) == pytest.approx(2 / 1024)
    assert fit.chi2_sf(7.815, 3) == pytest.approx(0.05, abs=2e-3)
    assert fit.chi2_sf(3.841, 1) == pytest.approx(0.05, abs=2e-3)
    assert fit.chi2_sf(30.0, 3) < 1e-5
    lo, hi = fit.wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert fit.kendall_tau(list("abcd"), list("abcd")) == 1.0
    assert fit.kendall_tau(list("abcd"), list("dcba")) == -1.0


def test_pages_are_blind_and_relative(tmp_path):
    m = arena.demo(tmp_path / "demo", entrants=5, lines=2)
    sets = design.generate(design.load_manifest(m), pairs_per_entrant=2, ranks_per_entrant=1, repeats=1)
    pages = arena.build_pages(sets, tmp_path / "pages", "20261101")
    assert len(pages) == sets["sittings"]
    html = pages[0].read_text()
    data = json.loads(html.split('type="application/json">', 1)[1].split("</script>", 1)[0])
    assert data["export_name"].endswith("_20261101.json")
    for t in data["trials"]:
        assert set(t) == {"id", "kind", "line", "text", "clips"}, "no entrant id, label or repeat flag on the page"
        for c in t["clips"]:
            assert not c.startswith("/") and re.fullmatch(r"clips/[0-9a-f]{16}\.wav", c)
            assert (pages[0].parent / c).resolve().exists()
    assert not re.search(r"clips/e0\d-l", html)
    for i in range(1, 6):
        assert f"clips/e{i:02d}-" not in html and f"e{i:02d}-l" not in html and f"tone {i}" not in html


def test_cli_end_to_end(tmp_path, capsys):
    m = arena.demo(tmp_path / "demo", entrants=6, lines=3)
    sets_p = tmp_path / "sets.json"
    assert (
        arena.main(
            [
                "generate",
                str(m),
                "--out",
                str(sets_p),
                "--pairs",
                "6",
                "--ranks",
                "4",
                "--seed",
                "3",
            ]
        )
        == 0
    )
    st = tmp_path / "strengths.json"
    st.write_text(json.dumps({f"e{i:02d}": 2.0 - 0.6 * i for i in range(1, 7)}))
    ans = tmp_path / "answers.json"
    assert arena.main(["simulate", str(sets_p), "--strengths", str(st), "--out", str(ans)]) == 0
    out = tmp_path / "score.json"
    assert arena.main(["score", str(sets_p), str(ans), "--bootstrap", "200", "--json", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["joint"]["top"] in ("e01", "e02")
    assert res["joint"]["rows"][0]["label"].startswith("tone ")
    assert {"bradley_terry", "plackett_luce", "position_bias", "consistency"} <= set(res)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": "nope", "answers": []}))
    with pytest.raises(SystemExit):
        arena.read_answers([bad])
    capsys.readouterr()


def _unheard_sets() -> dict:
    return {
        "name": "u",
        "entrants": [{"id": e} for e in "abcd"],
        "trials": [
            {"id": "p1", "kind": "pair", "entrants": ["a", "b"]},
            {"id": "p2", "kind": "pair", "entrants": ["b", "a"], "repeat_of": "p1"},
            {"id": "r1", "kind": "rank", "entrants": ["a", "b", "c", "d"]},
        ],
    }


def _row(trial: str, heard: bool = True, **kw) -> dict:
    return {"trial": trial, "kind": "rank" if trial.startswith("r") else "pair", "heard": heard, **kw}


def test_a_call_that_was_never_played_is_no_answer():
    # the page exports a skipped pair as answer 0, heard false: not a "no preference"
    sets = _unheard_sets()
    ans = [_row("p1", answer=-1, marked=True), _row("p2", heard=False, answer=0, marked=False),
           _row("r1", heard=False, order=[])]
    assert [o["trial"] for o in fit.observations(sets, ans)] == ["p1"]
    pb = fit.position_bias(sets, ans)["pair"]
    assert (pb["left"], pb["right"], pb["same"]) == (1, 0, 0)
    assert fit.consistency(sets, ans)["pairs"]["n"] == 0, "an unplayed repeat is not read against its original"
    heard = [ans[0], _row("p2", answer=0, marked=False)]
    assert fit.position_bias(sets, heard)["pair"]["same"] == 1, "heard but unmarked is still 0"
    assert fit.consistency(sets, heard)["pairs"]["half"] == 1


def test_score_names_the_answers_it_did_not_use():
    sets = _unheard_sets()
    ans = [_row("p1", answer=-1, marked=True), _row("p2", heard=False, answer=0, marked=False),
           _row("r1", order=[], same=True, marked=True), _row("t013", answer=1, marked=True)]
    res = arena.score(sets, ans, b=10)
    assert res["answers"] == 4 and res["joint"]["n_trials"] == 1
    assert res["not_used"] == {"total": 3, "not_in_sets": 1, "unheard": 1, "rank_same": 1}
    assert arena.score(sets, ans[:1], b=10)["not_used"] == {"total": 0}
    bad = [_row("p1", answer="anything_else_wrong", marked=True), _row("r1", order=[], marked=False)]
    assert arena.score(sets, bad, b=10)["not_used"] == {"total": 2, "anything_else_wrong": 1, "rank_unmarked": 1}


def test_the_pages_own_repeat_is_named_by_score_and_read_by_the_key(tmp_path, capsys):
    m = arena.demo(tmp_path / "demo", entrants=4, lines=2)
    sets = design.generate(design.load_manifest(m), pairs_per_entrant=2, ranks_per_entrant=0, repeats=0, seed=1)
    sets_p = tmp_path / "sets.json"
    sets_p.write_text(json.dumps(sets))
    page = arena.build_pages(sets, tmp_path / "pages")[0]
    key = json.loads(arena.key_path_for(page).read_text())
    ans = {"schema": arena.ANSWERS_SCHEMA, "name": sets["name"], "sitting": 1,
           "answers": [_row(t["trial"], answer=-1, marked=True) for t in key["trials"]]}
    ans_p = tmp_path / "answers.json"
    ans_p.write_text(json.dumps(ans))
    assert arena.main(["score", str(sets_p), str(ans_p), "--bootstrap", "10"]) == 0
    out = capsys.readouterr()
    assert json.loads(out.out)["not_used"] == {"total": 1, "not_in_sets": 1}
    assert "1 of" in out.err and "arena_key.py decode" in out.err
    decoded = arena.key_mod.decode(key, ans)
    assert sum(decoded["summary"]["repeats"].values()) == 1, "the key reads the page's own repeat"


def test_score_refuses_another_arenas_answers(tmp_path, capsys):
    sets_p, ans_p = tmp_path / "sets.json", tmp_path / "answers.json"
    sets_p.write_text(json.dumps(_unheard_sets()))
    for name in ({"name": "other"}, {}):
        ans_p.write_text(json.dumps({"schema": arena.ANSWERS_SCHEMA, **name, "sitting": 1,
                                     "answers": [_row("p1", answer=-1, marked=True)]}))
        assert arena.main(["score", str(sets_p), str(ans_p), "--bootstrap", "10"]) == 2
        out = capsys.readouterr()
        assert out.out == "" and "answers are for" in out.err


def test_clip_text_cannot_break_out_of_the_pages_data_block(tmp_path):
    m = arena.demo(tmp_path / "demo", entrants=4, lines=2)
    sets = design.generate(design.load_manifest(m), pairs_per_entrant=2, ranks_per_entrant=0, repeats=0, seed=1)
    text = "a <!--<script> b </script> c"
    for t in sets["trials"]:
        t["text"] = text
    html = arena.build_pages(sets, tmp_path / "pages")[0].read_text()
    block = html.split('type="application/json">', 1)[1].split("</script>", 1)[0]
    assert "<" not in block, "`<!--<script>` puts an HTML parser in a state `</script>` does not end"
    assert {t["text"] for t in json.loads(block)["trials"]} == {text}


def test_concurrence_spreads_for_rank_sets():
    sets = design.generate(manifest(8, 6), pairs_per_entrant=0, ranks_per_entrant=6, repeats=0, seed=1)
    met = {}
    for t in sets["trials"]:
        for a, b in combinations(sorted(t["entrants"]), 2):
            met[(a, b)] = met.get((a, b), 0) + 1
    assert len(met) == 28, "every pair of 8 entrants meets in some rank set"
    assert max(met.values()) - min(met.values()) <= 3


PAGE_CHECK_JS = r"""// Drive one arena page in happy-dom (no audio is fetched or played): answers stay locked until every clip was
// heard, a pair answers by key, a rank set fills its last place itself, and the export carries no entrant id.
//   node|bun page_check.mjs PAGE.html HAPPY_DOM_PACKAGE_JSON
// HAPPY_DOM_PACKAGE_JSON is any package.json whose node_modules holds happy-dom. Prints one JSON line.
import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';

const [page, from] = process.argv.slice(2);
const {Window} = createRequire(from)('happy-dom');
const window = new Window({url: 'file:///arena.html', settings: {enableJavaScriptEvaluation: true, suppressInsecureJavaScriptEnvironmentWarning: true,
  disableJavaScriptFileLoading: true, disableCSSFileLoading: true, navigation: {disableMainFrameNavigation: true}}});
const plays = [];
window.HTMLMediaElement.prototype.play = function () { plays.push(this.src); this.dispatchEvent(new window.Event('playing')); return Promise.resolve(); };
window.HTMLMediaElement.prototype.pause = function () {};
const errors = [];
window.addEventListener('error', (e) => errors.push(String(e.error || e.message)));
window.document.write(readFileSync(page, 'utf8'));
await window.happyDOM.waitUntilComplete();
const d = window.document;
const D = JSON.parse(d.getElementById('data').textContent);
const key = (code, shiftKey = false) => d.dispatchEvent(new window.KeyboardEvent('keydown', {code, shiftKey, bubbles: true}));
const store = () => JSON.parse(window.localStorage.getItem('voice-arena/' + D.name + '/s' + D.sitting) || '{"answers":{}}');
const out = {errors, playsOnLoad: plays.length, trials: D.trials.length, kinds: {}};
const firstRank = (D.trials.find((t) => t.kind === 'rank') || {}).id;
out.middleLabel = d.querySelector('#pairAnswers button[data-a="0"] .lbl').textContent;
out.rankSameLabel = (d.querySelector('#rankSame .lbl') || {}).textContent;
for (const t of D.trials) {
  const before = Object.keys(store().answers).length;
  if (t.kind === 'pair') {
    key('Digit2', true); // locked: nothing heard yet
    out.kinds.pairLocked = Object.keys(store().answers).length === before;
    key('Digit1'); key('Digit2'); key('Digit1', true);
    out.kinds.pairAnswered = store().answers[t.id] === -1;
  } else if (t.id === firstRank) {
    // key 0 on a rank set is Same, as on a pair: no preference among them
    key('Digit0');
    out.kinds.rankSameLocked = store().answers[t.id] === undefined;
    t.clips.forEach((_, i) => key('Digit' + (i + 1)));
    key('Digit0');
    out.kinds.rankSame = store().answers[t.id] === 0;
    out.kinds.rankSameMovedOn = !/call 1$/.test(d.getElementById('count').textContent) || D.trials[0].id !== t.id;
  } else {
    key('Digit1', true);
    out.kinds.rankLocked = store().answers[t.id] === undefined;
    t.clips.forEach((_, i) => key('Digit' + (i + 1)));
    out.kinds.rankLabels = [...d.querySelectorAll('.play')].every((b) => !/undefined/.test(b.textContent));
    key('Digit3', true); key('Digit1', true);
    out.kinds.rankPartial = JSON.stringify(store().answers[t.id]) === '[2,0]';
    key('Digit2', true);
    for (let i = 4; i < t.clips.length; i++) key('Digit' + i, true); // a rank-5 set takes one pick more
    out.kinds.rankFilled = (store().answers[t.id] || []).length === t.clips.length;
  }
  // the page moved on to the next undecided call by itself
}
out.plays = plays.length;
let body = null;
window.URL.createObjectURL = (blob) => { body = blob; return 'blob:x'; };
d.getElementById('export').click();
await window.happyDOM.waitUntilComplete();
const text = body ? await body.text() : '';
const exp = text ? JSON.parse(text) : {answers: []};
out.exported = exp.answers.length;
out.schema = exp.schema;
out.noEntrants = exp.answers.every((a) => !('entrants' in a) && !('repeat_of' in a));
out.allMarked = exp.answers.every((a) => a.marked);
out.sameRank = exp.answers.find((a) => a.trial === firstRank) || null;
out.sameOnlyThere = exp.answers.filter((a) => a.same).map((a) => a.trial);
console.log(JSON.stringify(out));
await window.happyDOM.close();
"""


def _happy_dom() -> str | None:
    """A package.json whose node_modules holds happy-dom: $HAPPY_DOM_PACKAGE_JSON, else one found above this folder."""
    env = os.environ.get("HAPPY_DOM_PACKAGE_JSON")
    if env:
        return env
    for up in HERE.parents:
        for pkg in (up / "package.json",):
            if (pkg.parent / "node_modules" / "happy-dom" / "package.json").exists():
                return str(pkg)
    return None


@pytest.mark.parametrize("rank_size", [4, 5])
def test_page_flow_in_happy_dom(tmp_path, rank_size):
    node, pkg = shutil.which("node"), _happy_dom()
    if not node or not pkg:
        pytest.skip("node and happy-dom are needed for the page flow check")
    m = arena.demo(tmp_path / "demo", entrants=6, lines=3)
    sets = design.generate(
        design.load_manifest(m),
        pairs_per_entrant=3,
        ranks_per_entrant=2,
        rank_size=rank_size,
        repeats=1,
    )
    page = arena.build_pages(sets, tmp_path / "pages")[0]
    check = tmp_path / "page_check.mjs"
    check.write_text(PAGE_CHECK_JS)
    run = subprocess.run(
        [node, str(check), str(page), pkg],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert out["errors"] == [] and out["playsOnLoad"] == 0, "nothing plays by itself"
    assert all(out["kinds"].values()), out["kinds"]
    assert out["exported"] == out["trials"] and out["allMarked"] and out["noEntrants"]
    assert out["schema"] == "voice-tune-arena-answers/1"
    assert out["middleLabel"] == "Same" and out["rankSameLabel"] == "Same"  # one word for no preference
    assert out["sameRank"] == {
        "trial": out["sameRank"]["trial"],
        "kind": "rank",
        "line": out["sameRank"]["line"],
        "heard": True,
        "order": [],
        "same": True,
        "marked": True,
    }
    assert out["sameOnlyThere"] == [out["sameRank"]["trial"]]


BAD_CLIP_JS = r"""// One pair whose first clip does not load: a click on it is no listen, and the page says so.
import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
const [page, from] = process.argv.slice(2);
const {Window} = createRequire(from)('happy-dom');
const window = new Window({url: 'file:///arena.html', settings: {enableJavaScriptEvaluation: true, suppressInsecureJavaScriptEnvironmentWarning: true,
  disableJavaScriptFileLoading: true, disableCSSFileLoading: true, navigation: {disableMainFrameNavigation: true}}});
let broken = true;
window.HTMLMediaElement.prototype.load = function () {};
window.HTMLMediaElement.prototype.pause = function () {};
window.HTMLMediaElement.prototype.play = function () {
  if (broken) { this.dispatchEvent(new window.Event('error')); return Promise.reject(Object.assign(new Error('no source'), {name: 'NotSupportedError'})); }
  this.dispatchEvent(new window.Event('playing')); return Promise.resolve();
};
window.document.write(readFileSync(page, 'utf8'));
await window.happyDOM.waitUntilComplete();
const d = window.document, plays = d.querySelectorAll('.play');
const look = () => ({heard: d.querySelectorAll('.card.heard').length, locked: d.querySelector('#pairAnswers button').disabled,
  hint: d.getElementById('hint').textContent});
plays[0].click(); await window.happyDOM.waitUntilComplete();
const out = {failed: look()};
broken = false;
d.querySelectorAll('.play')[0].click(); d.querySelectorAll('.play')[1].click(); await window.happyDOM.waitUntilComplete();
out.played = look();
console.log(JSON.stringify(out));
await window.happyDOM.close();
"""


def test_a_clip_that_does_not_play_is_not_heard(tmp_path):
    node, pkg = shutil.which("node"), _happy_dom()
    if not node or not pkg:
        pytest.skip("node and happy-dom are needed for the page flow check")
    m = arena.demo(tmp_path / "demo", entrants=2, lines=2)
    sets = design.generate(design.load_manifest(m), pairs_per_entrant=1, ranks_per_entrant=0, repeats=0)
    page = arena.build_pages(sets, tmp_path / "pages")[0]
    check = tmp_path / "bad_clip.mjs"
    check.write_text(BAD_CLIP_JS)
    run = subprocess.run([node, str(check), str(page), pkg], capture_output=True, text=True, timeout=120, check=True)
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert out["failed"]["heard"] == 0 and out["failed"]["locked"]
    assert "Clip A" in out["failed"]["hint"] and "clips folder" in out["failed"]["hint"]
    assert out["played"] == {"heard": 2, "locked": False, "hint": ""}


# ---------------------------------------------------------------- level match (page --level-match)


def _sine(path: Path, amp: float, hz: float = 997.0, seconds: float = 2.0, sr: int = 24000) -> Path:
    n = int(sr * seconds)
    x = np.round(amp * 32767 * np.sin(2 * np.pi * hz * np.arange(n) / sr)).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x.tobytes())
    return path


def _pcm(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64)


@pytest.mark.parametrize("sr,tol", [(48000, 0.05), (24000, 0.2)])
def test_lufs_of_a_full_scale_997_hz_sine_is_minus_three(sr, tol):
    """ITU-R BS.1770-4: a 0 dBFS 997 Hz sine in one channel reads -3.01 LKFS."""
    x = list(np.sin(2 * np.pi * 997.0 * np.arange(int(sr * 2)) / sr))
    assert abs(level.integrated_lufs(x, sr) - (-3.01)) < tol
    assert abs(level.rms_db(x) - (-3.01)) < 0.01


def test_k_weighting_at_48_khz_equals_the_published_coefficients():
    b1, a1 = level._shelf(48000)
    b2, a2 = level._highpass(48000)
    assert np.allclose(b1, [1.53512485958697, -2.69169618940638, 1.19839281085285], atol=1e-6)
    assert np.allclose(a1, [1.0, -1.69065929318241, 0.73248077421585], atol=1e-6)
    assert np.allclose(b2, [1.0, -2.0, 1.0]) and np.allclose(a2, [1.0, -1.99004745483398, 0.99007225036621], atol=1e-6)


def _two_level_sets(tmp_path):
    ents = [{"id": "e01", "label": "quiet"}, {"id": "e02", "label": "loud"}]
    clips = []
    for ln in range(3):
        clips.append(
            {
                "entrant": "e01",
                "line": ln,
                "text": f"line {ln}",
                "path": str(_sine(tmp_path / "src" / f"q{ln}.wav", 0.05, 300 + 50 * ln)),
            }
        )
        clips.append(
            {
                "entrant": "e02",
                "line": ln,
                "text": f"line {ln}",
                "path": str(_sine(tmp_path / "src" / f"l{ln}.wav", 0.5, 330 + 50 * ln)),
            }
        )
    m = {"schema": design.MANIFEST_SCHEMA, "name": "lvl", "entrants": ents, "clips": clips}
    return design.generate(m, pairs_per_entrant=3, ranks_per_entrant=0, repeats=0, seed=1)


def test_level_match_is_off_by_default(tmp_path):
    sets = _two_level_sets(tmp_path)
    pages = arena.build_pages(sets, tmp_path / "pages")
    assert "level_match" not in sets
    data = json.loads(pages[0].read_text().split('type="application/json">', 1)[1].split("</script>", 1)[0])
    src = {os.stat(c).st_ino for t in sets["trials"] for c in t["clips"]}
    page = {os.stat(pages[0].parent / c).st_ino for t in data["trials"] for c in t["clips"]}
    assert page == src  # the clips are links to the renders, as before


def test_level_match_writes_gain_only_copies_at_one_loudness(tmp_path):
    sets = _two_level_sets(tmp_path)
    src = sorted({c for t in sets["trials"] for c in t["clips"]})
    before = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in src}
    pages = arena.build_pages(sets, tmp_path / "pages", level={"method": "lufs", "target": -23.0, "ceiling": -1.0})
    lm = sets["level_match"]
    assert lm["method"] == "lufs" and lm["target_used"] == -23.0
    assert {r["source"] for r in lm["clips"]} == set(src)
    assert {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in src} == before  # renders untouched
    for r in lm["clips"]:
        out = pages[0].parent / r["page_clip"]
        assert out.exists() and os.stat(out).st_ino != os.stat(r["source"]).st_ino
        assert abs(level.integrated_lufs(list(_pcm(out) / 32768.0), 24000) - (-23.0)) < 0.1
        a, b = _pcm(Path(r["source"])), _pcm(out)
        k = 10 ** (r["gain_db"] / 20)
        assert np.max(np.abs(b - np.round(a * k))) <= 1  # gain only
    gains = {Path(r["source"]).name[0]: r["gain_db"] for r in lm["clips"]}
    assert gains["q"] > 0 > gains["l"]


def test_level_match_lowers_the_common_target_under_the_peak_ceiling(tmp_path):
    sets = _two_level_sets(tmp_path)
    arena.build_pages(sets, tmp_path / "pages", level={"method": "rms", "target": -3.0, "ceiling": -1.0})
    lm = sets["level_match"]
    assert lm["target_used"] < -3.0
    assert all(r["peak_after_db"] <= -1.0 + 0.01 for r in lm["clips"])
    assert len({round(r["after_db"], 1) for r in lm["clips"]}) == 1


def test_page_cli_level_match_records_the_gains_in_the_sets_file(tmp_path):
    sets = _two_level_sets(tmp_path)
    sp = tmp_path / "sets.json"
    sp.write_text(json.dumps(sets))
    assert arena.main(["page", str(sp), "--out-dir", str(tmp_path / "p0")]) == 0
    assert "level_match" not in json.loads(sp.read_text())
    assert arena.main(["page", str(sp), "--out-dir", str(tmp_path / "p1"), "--level-match", "lufs"]) == 0
    lm = json.loads(sp.read_text())["level_match"]
    assert lm["method"] == "lufs" and len(lm["clips"]) == 6 and all("gain_db" in r for r in lm["clips"])


def test_read_pcm16_hardens_symlinks_non_regular_and_truncated_pcm(tmp_path: Path):
    real_dir = tmp_path / "wav_real"
    real_dir.mkdir()
    good = _sine(real_dir / "tone.wav", 0.25, seconds=0.1, sr=24000)
    pcm, sr, ch = level.read_pcm16(good)
    assert sr == 24000 and ch == 1 and len(pcm) == 2400

    sym = tmp_path / "sym.wav"
    sym.symlink_to(good)
    with pytest.raises(ValueError, match="symlink"):
        level.read_pcm16(sym)

    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        level.read_pcm16(sym_dir / "tone.wav")

    with pytest.raises(ValueError, match="traversal"):
        level.read_pcm16(real_dir / ".." / "wav_real" / "tone.wav")

    with pytest.raises(ValueError, match="regular WAV"):
        level.read_pcm16(real_dir)

    trunc = tmp_path / "trunc.wav"
    trunc.write_bytes(good.read_bytes()[:-20])
    with pytest.raises(ValueError, match="truncated PCM"):
        level.read_pcm16(trunc)

    empty = tmp_path / "empty.wav"
    with wave.open(str(empty), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"")
    with pytest.raises(ValueError, match="empty WAV"):
        level.read_pcm16(empty)

    pcm8 = tmp_path / "pcm8.wav"
    with wave.open(str(pcm8), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(24000)
        w.writeframes(b"\x80" * 64)
    with pytest.raises(ValueError, match="16-bit PCM"):
        level.read_pcm16(pcm8)


def test_write_gain_blind_clip_and_build_pages_harden_symlinks_and_partial_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    src_dir = tmp_path / "src_real"
    src_dir.mkdir()
    src = _sine(src_dir / "clip.wav", 0.2, seconds=0.2, sr=24000)

    # write_gain: refuses symlink dst, symlink ancestor dst, traversal, in-place, non-finite gain, and partial writes.
    out_dir = tmp_path / "out_real"
    out_dir.mkdir()
    dst_ok = out_dir / "gained.wav"
    assert level.write_gain(src, dst_ok, -3.0) == 0
    orig_bytes = dst_ok.read_bytes()

    sym_dst = out_dir / "sym_dst.wav"
    sym_dst.symlink_to(dst_ok)
    with pytest.raises(ValueError, match="symlink"):
        level.write_gain(src, sym_dst, -3.0)

    sym_out_dir = tmp_path / "sym_out"
    sym_out_dir.symlink_to(out_dir)
    with pytest.raises(ValueError, match="symlink"):
        level.write_gain(src, sym_out_dir / "x.wav", -3.0)

    with pytest.raises(ValueError, match="traversal"):
        level.write_gain(src, out_dir / ".." / "out_real" / "x.wav", -3.0)
    with pytest.raises(ValueError, match="in-place"):
        level.write_gain(src, src, -3.0)
    with pytest.raises(ValueError, match="finite"):
        level.write_gain(src, out_dir / "nan.wav", float("nan"))

    def _boom_fsync(_fd: int) -> None:
        raise OSError("simulated disk error")

    monkeypatch.setattr(os, "fsync", _boom_fsync)
    with pytest.raises(OSError, match="simulated disk error"):
        level.write_gain(src, dst_ok, 3.0)
    monkeypatch.undo()
    assert dst_ok.read_bytes() == orig_bytes
    assert not list(out_dir.glob("*.tmp"))

    # blind_clip: refuses symlink input, symlink ancestor input, non-regular input, symlink clip dest/dir; atomic copy fallback works.
    sym_clip = tmp_path / "sym_clip.wav"
    sym_clip.symlink_to(src)
    with pytest.raises(ValueError, match="symlink"):
        arena.blind_clip(str(sym_clip), tmp_path / "p_sym_in", "s1")

    sym_src_dir = tmp_path / "sym_src_dir"
    sym_src_dir.symlink_to(src_dir)
    with pytest.raises(ValueError, match="symlink"):
        arena.blind_clip(str(sym_src_dir / "clip.wav"), tmp_path / "p_sym_anc", "s1")

    with pytest.raises(ValueError, match="non-regular"):
        arena.blind_clip(str(src_dir), tmp_path / "p_dir_in", "s1")

    p_sym_clips = tmp_path / "p_sym_clips"
    p_sym_clips.mkdir()
    (p_sym_clips / "clips").symlink_to(out_dir)
    with pytest.raises(ValueError, match="symlink"):
        arena.blind_clip(str(src), p_sym_clips, "s1")

    p_copy = tmp_path / "p_copy"
    monkeypatch.setattr(os, "link", lambda *a, **kw: (_ for _ in ()).throw(OSError("EXDEV")))
    rel = arena.blind_clip(str(src), p_copy, "s1")
    monkeypatch.undo()
    assert (p_copy / rel).read_bytes() == src.read_bytes()
    assert not list((p_copy / "clips").glob("*.tmp"))

    # build_pages: refuses symlink clip on non-level-matched page, symlink out_dir/key_dir, pre-existing symlink page/key, and CLI returns 2.
    sets = _two_level_sets(tmp_path)
    bad_sets = json.loads(json.dumps(sets))
    bad_sets["trials"][0]["clips"][0] = str(sym_clip)
    with pytest.raises(ValueError, match="symlink"):
        arena.build_pages(bad_sets, tmp_path / "pages_bad_clip")

    with pytest.raises(ValueError, match="symlink"):
        arena.build_pages(sets, sym_out_dir)

    with pytest.raises(ValueError, match="symlink"):
        arena.build_pages(sets, tmp_path / "pages_bad_keydir", key_dir=sym_out_dir)

    pre_dir = tmp_path / "pages_pre_sym"
    pre_dir.mkdir()
    (pre_dir / "lvl-s1.html").symlink_to(dst_ok)
    with pytest.raises(ValueError, match="symlink"):
        arena.build_pages(sets, pre_dir)

    pre_key_dir = tmp_path / "pages_pre_key_sym"
    pre_key_dir.mkdir()
    pre_keys = tmp_path / "pages_pre_key_sym-keys"
    pre_keys.mkdir()
    (pre_keys / "lvl-s1.key.json").symlink_to(dst_ok)
    with pytest.raises(ValueError, match="symlink"):
        arena.build_pages(sets, pre_key_dir)

    sp = tmp_path / "sets_guard.json"
    sp.write_text(json.dumps(sets), encoding="utf-8")
    sym_sp = tmp_path / "sym_sets_guard.json"
    sym_sp.symlink_to(sp)
    assert arena.main(["page", str(sym_sp), "--out-dir", str(tmp_path / "cli_out")]) == 2
    assert "symlink" in capsys.readouterr().err
    assert arena.main(["page", str(sp), "--out-dir", str(sym_out_dir)]) == 2
    assert "symlink" in capsys.readouterr().err


def test_load_manifest_generate_simulate_demo_harden_symlinks_nan_traversal_and_atomic_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    demo_dir = tmp_path / "demo_ok"
    m_path = arena.demo(demo_dir, entrants=4, lines=2)
    loaded = design.load_manifest(m_path)
    assert loaded["schema"] == design.MANIFEST_SCHEMA and len(loaded["entrants"]) == 4

    # load_manifest: refuses symlink manifest, symlink ancestor, traversal, NaN JSON, symlink/traversal clip paths.
    sym_m = tmp_path / "sym_manifest.json"
    sym_m.symlink_to(m_path)
    with pytest.raises(design.DesignError, match="symlink"):
        design.load_manifest(sym_m)

    sym_demo_dir = tmp_path / "sym_demo_dir"
    sym_demo_dir.symlink_to(demo_dir)
    with pytest.raises(design.DesignError, match="symlink"):
        design.load_manifest(sym_demo_dir / "manifest.json")

    with pytest.raises(design.DesignError, match="traversal"):
        design.load_manifest(demo_dir / ".." / "demo_ok" / "manifest.json")

    nan_m = tmp_path / "nan_manifest.json"
    nan_m.write_text('{"schema": "voice-tune-arena-manifest/1", "entrants": [], "clips": [], "x": NaN}\n', encoding="utf-8")
    with pytest.raises(design.DesignError, match="non-finite"):
        design.load_manifest(nan_m)

    bad_clip_dir = tmp_path / "bad_clip_manifest"
    bad_clip_dir.mkdir()
    (bad_clip_dir / "clips").mkdir()
    (bad_clip_dir / "clips" / "sym.wav").symlink_to(demo_dir / "clips" / "e01-l1.wav")
    sym_clip_m = bad_clip_dir / "manifest.json"
    sym_clip_m.write_text(
        json.dumps(
            {
                "schema": design.MANIFEST_SCHEMA,
                "name": "x",
                "entrants": [{"id": "e1"}, {"id": "e2"}],
                "clips": [{"entrant": "e1", "line": 1, "path": "clips/sym.wav"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(design.DesignError, match="symlink"):
        design.load_manifest(sym_clip_m)

    trav_clip_m = bad_clip_dir / "trav_manifest.json"
    trav_clip_m.write_text(
        json.dumps(
            {
                "schema": design.MANIFEST_SCHEMA,
                "name": "x",
                "entrants": [{"id": "e1"}, {"id": "e2"}],
                "clips": [{"entrant": "e1", "line": 1, "path": "../demo_ok/clips/e01-l1.wav"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(design.DesignError, match="traversal"):
        design.load_manifest(trav_clip_m)

    # generate: refuses symlink manifest, symlink/traversal/in-place --out, and preserves existing file on fsync error.
    sets_p = tmp_path / "gen_sets.json"
    assert arena.main(["generate", str(m_path), "--out", str(sets_p), "--pairs", "2", "--ranks", "0", "--repeats", "0"]) == 0
    _ = capsys.readouterr()
    orig_sets = sets_p.read_bytes()

    assert arena.main(["generate", str(sym_m), "--out", str(tmp_path / "g1.json")]) == 2
    assert "symlink" in capsys.readouterr().err
    sym_out = tmp_path / "sym_gen_out.json"
    sym_out.symlink_to(sets_p)
    assert arena.main(["generate", str(m_path), "--out", str(sym_out), "--pairs", "2", "--ranks", "0", "--repeats", "0"]) == 2
    assert "symlink" in capsys.readouterr().err
    assert arena.main(["generate", str(m_path), "--out", str(m_path), "--pairs", "2", "--ranks", "0", "--repeats", "0"]) == 2
    assert "in-place" in capsys.readouterr().err
    assert arena.main(["generate", str(m_path), "--out", str(demo_dir / ".." / "g_trav.json"), "--pairs", "2", "--ranks", "0", "--repeats", "0"]) == 2
    assert "traversal" in capsys.readouterr().err

    monkeypatch.setattr(os, "fsync", lambda _fd: (_ for _ in ()).throw(OSError("disk error")))
    assert arena.main(["generate", str(m_path), "--out", str(sets_p), "--pairs", "2", "--ranks", "0", "--repeats", "0"]) == 2
    monkeypatch.undo()
    _ = capsys.readouterr()
    assert sets_p.read_bytes() == orig_sets
    assert not list(tmp_path.glob(".gen_sets.json.*.tmp"))

    # simulate: refuses symlink sets/strengths/out, NaN strengths, non-finite bias/margin, in-place overwrite, atomic write.
    st_p = tmp_path / "strengths.json"
    st_p.write_text(json.dumps({f"e{i:02d}": 1.0 - 0.3 * i for i in range(1, 5)}), encoding="utf-8")
    ans_p = tmp_path / "sim_ans.json"
    assert arena.main(["simulate", str(sets_p), "--strengths", str(st_p), "--out", str(ans_p)]) == 0
    _ = capsys.readouterr()
    orig_ans = ans_p.read_bytes()

    sym_st = tmp_path / "sym_strengths.json"
    sym_st.symlink_to(st_p)
    assert arena.main(["simulate", str(sets_p), "--strengths", str(sym_st), "--out", str(tmp_path / "a1.json")]) == 2
    assert "symlink" in capsys.readouterr().err
    nan_st = tmp_path / "nan_strengths.json"
    nan_st.write_text('{"e01": NaN, "e02": 0.0}\n', encoding="utf-8")
    assert arena.main(["simulate", str(sets_p), "--strengths", str(nan_st), "--out", str(tmp_path / "a2.json")]) == 2
    assert "non-finite" in capsys.readouterr().err
    assert arena.main(["simulate", str(sets_p), "--strengths", str(st_p), "--out", str(tmp_path / "a3.json"), "--left-bias", "nan"]) == 2
    assert "finite" in capsys.readouterr().err
    assert arena.main(["simulate", str(sets_p), "--strengths", str(st_p), "--out", str(sets_p)]) == 2
    assert "in-place" in capsys.readouterr().err

    monkeypatch.setattr(os, "fsync", lambda _fd: (_ for _ in ()).throw(OSError("disk error")))
    assert arena.main(["simulate", str(sets_p), "--strengths", str(st_p), "--out", str(ans_p)]) == 2
    monkeypatch.undo()
    _ = capsys.readouterr()
    assert ans_p.read_bytes() == orig_ans
    assert not list(tmp_path.glob(".sim_ans.json.*.tmp"))

    # demo: refuses symlink out_dir, traversal, symlink clips/manifest, invalid entrants, and fsync error.
    assert arena.main(["demo", str(sym_demo_dir)]) == 2
    assert "symlink" in capsys.readouterr().err
    assert arena.main(["demo", str(demo_dir / ".." / "demo_trav")]) == 2
    assert "traversal" in capsys.readouterr().err
    assert arena.main(["demo", str(tmp_path / "demo_bad_ent"), "--entrants", "1"]) == 2
    assert "entrants" in capsys.readouterr().err
    pre_demo = tmp_path / "pre_demo"
    pre_demo.mkdir()
    (pre_demo / "clips").symlink_to(demo_dir / "clips")
    assert arena.main(["demo", str(pre_demo), "--entrants", "2", "--lines", "1"]) == 2
    assert "symlink" in capsys.readouterr().err


def test_arena_plant_hardens_symlinks_traversal_nonfinite_and_atomic_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    import arena_plant as plant_mod

    src_dir = tmp_path / "src_real"
    src_dir.mkdir()
    src = _sine(src_dir / "take.wav", 0.3, seconds=1.2, sr=24000)
    out_dir = tmp_path / "out_real"
    out_dir.mkdir()

    sym_src = tmp_path / "sym_take.wav"
    sym_src.symlink_to(src)
    assert plant_mod.main([str(sym_src), str(out_dir / "p1.wav")]) == 2
    assert "symlink" in capsys.readouterr().err

    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(out_dir)
    assert plant_mod.main([str(src), str(sym_dir / "p2.wav")]) == 2
    assert "symlink" in capsys.readouterr().err

    sym_dst = out_dir / "sym_dst.wav"
    sym_dst.symlink_to(src)
    assert plant_mod.main([str(src), str(sym_dst)]) == 2
    assert "symlink" in capsys.readouterr().err

    assert plant_mod.main([str(src), str(out_dir / ".." / "out_real" / "p3.wav")]) == 2
    assert "traversal" in capsys.readouterr().err
    assert plant_mod.main([str(src), str(src)]) == 2
    assert "in-place" in capsys.readouterr().err
    assert plant_mod.main([str(src), str(out_dir / "p4.wav"), "--ms", "nan"]) == 2
    assert "finite" in capsys.readouterr().err
    assert plant_mod.main([str(src), str(out_dir / "p5.wav"), "--at", "inf"]) == 2
    assert "finite" in capsys.readouterr().err

    dst_fail = out_dir / "p_fsync.wav"
    monkeypatch.setattr(os, "fsync", lambda _fd: (_ for _ in ()).throw(OSError("disk error")))
    assert plant_mod.main([str(src), str(dst_fail)]) == 2
    monkeypatch.undo()
    _ = capsys.readouterr()
    assert not dst_fail.exists() and not list(out_dir.glob("*.tmp"))

    dst_ok = out_dir / "p_ok.wav"
    assert plant_mod.main([str(src), str(dst_ok)]) == 0
    side = json.loads(capsys.readouterr().out)
    assert side["role"] == "dropout" and dst_ok.exists()
    assert plant_mod.main([str(src), str(dst_ok)]) == 2
    assert "exists" in capsys.readouterr().err


def test_the_page_does_not_promise_names_on_export():
    assert "export" not in design.DEFAULT_PURPOSE, "the export holds call ids and answers: it never shows a name"
