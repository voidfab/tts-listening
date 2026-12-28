"""The listen key and its decoder: an exported answers file plus the page's private key give per-call verdicts.

Also the page options the keyed pages need: a question per call, the three answer labels, and one sitting at a time.
Standard library only (the page drive runs when node and happy-dom are found, as in test_voice_tune_arena.py).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import arena_key as ak  # noqa: E402

import arena  # noqa: E402


def key(name: str = "demo-pref", sitting: int = 2) -> dict:
    return {
        "schema": ak.KEY_SCHEMA,
        "name": name,
        "sitting": sitting,
        "trials": [
            {"trial": "t001", "kind": "preference", "mood": "calm", "line": 6,
             "a": {"role": "strong", "clip": "x-strong-calm-6"}, "b": {"role": "live", "clip": "x-live-calm-6"}},
            {"trial": "t002", "kind": "preference", "mood": "calm", "line": 4,
             "a": {"role": "live", "clip": "x-live-calm-4"}, "b": {"role": "strong", "clip": "x-strong-calm-4"}},
            {"trial": "t003", "kind": "preference", "mood": "friendly", "line": 6,
             "a": {"role": "live", "clip": "x-live-friendly-6"}, "b": {"role": "strong", "clip": "x-strong-friendly-6"}},
            {"trial": "t004", "kind": "catch", "mood": "calm", "line": 1, "expect": "none",
             "a": {"role": "live", "clip": "x-live-calm-1"}, "b": {"role": "live", "clip": "x-live-calm-1"}},
            {"trial": "t005", "kind": "repeat", "mood": "calm", "line": 1,
             "a": {"role": "live", "clip": "x-live-calm-1"}, "b": {"role": "strong", "clip": "x-strong-calm-1"},
             "repeat_of": {"name": name, "sitting": 1, "trial": "t001", "a": "strong", "b": "live"}},
            {"trial": "t006", "kind": "attention", "mood": "calm", "line": 2, "expect": "click",
             "a": {"role": "passed", "clip": "x-pass"}, "b": {"role": "click", "clip": "x-pass+click"}},
        ],
    }


def answers(rows: list[tuple], name: str = "demo-pref", sitting: int = 2) -> dict:
    """rows: (trial, answer, marked, heard)."""
    return {
        "schema": "voice-tune-arena-answers/1", "name": name, "sitting": sitting, "saved_at": "test",
        "answers": [{"trial": t, "kind": "pair", "line": "1", "heard": h, "answer": a, "marked": m}
                    for t, a, m, h in rows],
    }


ALL = [("t001", -1, True, True), ("t002", 1, True, True), ("t003", 0, True, True),
       ("t004", 0, False, True), ("t005", 1, True, True), ("t006", 1, True, True)]


def by_trial(out: dict) -> dict:
    return {r["trial"]: r for r in out["trials"]}


def test_answers_map_through_the_sides_to_roles():
    out = by_trial(ak.decode(key(), answers(ALL)))
    assert out["t001"]["picked"] == "a" and out["t001"]["verdict"] == "strong"
    assert out["t002"]["picked"] == "b" and out["t002"]["verdict"] == "strong"
    assert out["t003"]["verdict"] == "none"
    assert out["t004"]["verdict"] == "none" and out["t004"]["marked"] is False, "heard but unmarked is 0"


def test_checks_pass_and_fail():
    out = ak.decode(key(), answers(ALL))
    t = by_trial(out)
    assert t["t004"]["check"] == "pass" and t["t006"]["check"] == "pass"
    assert out["summary"]["checks"] == {"pass": 2, "fail": 0, "unheard": 0}
    bad = by_trial(ak.decode(key(), answers([*ALL[:3], ("t004", -1, True, True), ALL[4], ("t006", -1, True, True)])))
    assert bad["t004"]["check"] == "fail" and bad["t006"]["check"] == "fail"


def test_unheard_is_left_out_and_missing_is_named():
    rows = [("t001", 0, False, False), *ALL[1:5]]  # t001 never heard, t006 absent
    out = ak.decode(key(), answers(rows))
    t = by_trial(out)
    assert t["t001"]["verdict"] == "unheard" and t["t006"]["verdict"] == "missing"
    assert out["summary"]["by_kind"]["preference"] == {"strong": 1, "none": 1, "unheard": 1}


def test_summary_tallies_moods_and_position():
    out = ak.decode(key(), answers(ALL))
    s = out["summary"]
    assert s["by_mood"]["calm"] == {"strong": 3}, "preference and repeat calls count; checks do not"
    assert s["by_mood"]["friendly"] == {"none": 1}
    assert s["position"] == {"decisive": 3, "to_a": 1, "to_b": 2, "p_two_sided": 1.0}


def test_position_p_two_sided_is_exact():
    import importlib.util

    fit = None
    if importlib.util.find_spec("numpy") is not None:
        import arena_fit as fit

    for k_val, n_val, want in ((0, 6, 0.0312), (6, 6, 0.0312), (0, 8, 0.0078), (3, 6, 1.0), (1, 3, 1.0)):
        assert round(ak.binom_two_sided(k_val, n_val), 4) == want
        if fit is not None:
            assert round(ak.binom_two_sided(k_val, n_val), 4) == round(fit.binom_two_sided(k_val, n_val), 4)

    # Zero decisive calls -> p_two_sided is None.
    all_ties = [(t["trial"], 0, True, True) for t in key()["trials"]]
    dec_zero = ak.decode(key(), answers(all_ties))
    assert dec_zero["summary"]["position"] == {"decisive": 0, "to_a": 0, "to_b": 0, "p_two_sided": None}

    # 6-0 left-biased key -> exact p_two_sided = 0.0312.
    skew_key = {
        "schema": ak.KEY_SCHEMA,
        "name": "skew-test",
        "sitting": 2,
        "trials": [
            {
                "trial": f"t{i:03d}",
                "kind": "preference",
                "mood": "calm",
                "line": i,
                "a": {"role": "strong", "clip": f"a{i}"},
                "b": {"role": "live", "clip": f"b{i}"},
            }
            for i in range(1, 7)
        ]
        + [
            {
                "trial": "t007",
                "kind": "repeat",
                "mood": "calm",
                "line": 1,
                "a": {"role": "strong", "clip": "a1"},
                "b": {"role": "live", "clip": "b1"},
                "repeat_of": {"name": "skew-test", "sitting": 1, "trial": "t001", "a": "strong", "b": "live"},
            },
            {
                "trial": "t008",
                "kind": "repeat",
                "mood": "calm",
                "line": 2,
                "a": {"role": "strong", "clip": "a2"},
                "b": {"role": "live", "clip": "b2"},
                "repeat_of": {"name": "skew-test", "sitting": 1, "trial": "t002", "a": "strong", "b": "live"},
            },
        ],
    }
    prior = answers([("t001", -1, True, True), ("t002", -1, True, True)], name="skew-test", sitting=1)
    ans_8a = answers([(f"t{i:03d}", -1, True, True) for i in range(1, 9)], name="skew-test", sitting=2)
    assert ak.decode(skew_key, ans_8a, [prior])["summary"]["position"]["p_two_sided"] == 0.0078


def test_repeat_reads_the_prior_sitting():
    prior = answers([("t001", -1, True, True)], sitting=1)
    t = by_trial(ak.decode(key(), answers(ALL), [prior]))
    assert t["t005"]["prior_verdict"] == "strong" and t["t005"]["agreement"] == "agree"
    flip = by_trial(ak.decode(key(), answers([*ALL[:4], ("t005", -1, True, True), ALL[5]]), [prior]))
    assert flip["t005"]["agreement"] == "flip"
    half = by_trial(ak.decode(key(), answers([*ALL[:4], ("t005", 0, True, True), ALL[5]]), [prior]))
    assert half["t005"]["agreement"] == "half"
    none = by_trial(ak.decode(key(), answers(ALL)))
    assert none["t005"]["agreement"] == "no prior"


def test_a_file_for_another_page_is_refused():
    with pytest.raises(ak.KeyMismatch):
        ak.decode(key(), answers(ALL, sitting=1))
    with pytest.raises(ak.KeyMismatch):
        ak.decode(key(), answers(ALL, name="other"))
    with pytest.raises(ak.KeyMismatch):
        ak.decode(key(), answers([*ALL, ("t099", 1, True, True)]))
    with pytest.raises(ak.KeyMismatch):
        ak.decode({**key(), "schema": "nope"}, answers(ALL))


def test_cli_writes_the_verdicts(tmp_path, capsys):
    k, a, p, o = (tmp_path / n for n in ("key.json", "a.json", "p.json", "out.json"))
    k.write_text(json.dumps(key()))
    a.write_text(json.dumps(answers(ALL)))
    p.write_text(json.dumps(answers([("t001", -1, True, True)], sitting=1)))
    assert ak.main(["decode", str(k), str(a), "--prior", str(p), "--out", str(o)]) == 0
    out = json.loads(o.read_text())
    assert out["schema"] == ak.VERDICTS_SCHEMA and len(out["trials"]) == 6
    assert "t005" in capsys.readouterr().out
    a.write_text(json.dumps(answers(ALL, sitting=1)))
    assert ak.main(["decode", str(k), str(a)]) == 2


# ---------------------------------------------------------------- page options the keyed pages use


def _tone(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x10\x00\xf0\xff" * 4000)
    return str(path)


def sets(tmp_path: Path) -> dict:
    clips = [_tone(tmp_path / "r" / f"c{i}.wav") for i in range(4)]
    return {
        "schema": "voice-tune-arena-sets/1", "name": "demo-pref", "question_pair": "Default question?",
        "question_rank": "", "purpose": "p", "seed": 1, "sittings": 2,
        "answer_labels_pair": ["A starts wrong", "Neither", "B starts wrong"],
        "entrants": [{"id": f"e{i}", "label": f"c{i}"} for i in range(4)],
        "trials": [
            {"id": "t001", "kind": "pair", "line": "1", "text": "x", "entrants": ["e0", "e1"], "clips": clips[:2],
             "sitting": 2, "question": "Which when it is calm?"},
            {"id": "t002", "kind": "pair", "line": "1", "text": "y", "entrants": ["e2", "e3"], "clips": clips[2:],
             "sitting": 2},
        ],
    }


def _data(page: Path) -> dict:
    text = page.read_text()
    start = text.index('<script id="data" type="application/json">') + len('<script id="data" type="application/json">')
    return json.loads(text[start:text.index("</script>", start)])


def test_page_carries_a_question_per_call_and_the_labels(tmp_path):
    pages = arena.build_pages(sets(tmp_path), tmp_path / "pages", "20261104", sitting=2)
    assert [p.name for p in pages] == ["demo-pref-s2.html"], "only the sitting asked for"
    d = _data(pages[0])
    assert d["sitting"] == 2 and d["export_name"] == "demo-pref-s2_20261104.json"
    assert d["trials"][0]["question"] == "Which when it is calm?" and "question" not in d["trials"][1]
    assert d["answer_labels"] == ["A starts wrong", "Neither", "B starts wrong"]


def test_page_without_options_is_unchanged(tmp_path):
    s = sets(tmp_path)
    s.pop("answer_labels_pair")
    s["trials"][0].pop("question")
    for t in s["trials"]:
        t["sitting"] = 1
    s["sittings"] = 1
    d = _data(arena.build_pages(s, tmp_path / "pages")[0])
    assert "answer_labels" not in d and all("question" not in t for t in d["trials"])


def test_bad_labels_or_sitting_refuse(tmp_path):
    s = sets(tmp_path)
    with pytest.raises(SystemExit):
        arena.build_pages(s, tmp_path / "pages", sitting=3)
    s["answer_labels_pair"] = ["only two", "labels"]
    with pytest.raises(SystemExit):
        arena.build_pages(s, tmp_path / "pages", sitting=2)


LABEL_CHECK_JS = r"""// Load one arena page in happy-dom (nothing plays): print the question and the answer labels of each call.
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
const out = {errors, questions: [], labels: [...d.querySelectorAll('#pairAnswers .lbl')].map((s) => s.textContent),
  keys: d.getElementById('keys').textContent};
out.questions.push(d.getElementById('q').textContent);
d.dispatchEvent(new window.KeyboardEvent('keydown', {code: 'ArrowRight', bubbles: true}));
out.questions.push(d.getElementById('q').textContent);
out.plays = plays.length;
console.log(JSON.stringify(out));
await window.happyDOM.close();
"""


def _happy_dom() -> str | None:
    env = os.environ.get("HAPPY_DOM_PACKAGE_JSON")
    if env:
        return env
    for up in HERE.parents:
        for pkg in (up / "package.json",):
            if (pkg.parent / "node_modules" / "happy-dom" / "package.json").exists():
                return str(pkg)
    return None


def test_page_shows_the_call_question_and_labels_in_happy_dom(tmp_path):
    node, pkg = shutil.which("node"), _happy_dom()
    if not node or not pkg:
        pytest.skip("node and happy-dom are needed for the page check")
    page = arena.build_pages(sets(tmp_path), tmp_path / "pages", sitting=2)[0]
    check = tmp_path / "label_check.mjs"
    check.write_text(LABEL_CHECK_JS)
    run = subprocess.run([node, str(check), str(page), pkg], capture_output=True, text=True, timeout=120, check=True)
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert out["errors"] == [] and out["plays"] == 0
    assert out["questions"] == ["Which when it is calm?", "Default question?"]
    assert out["labels"] == ["A starts wrong", "Neither", "B starts wrong"]
    assert "A starts wrong" in out["keys"] and "prefer A" not in out["keys"]


def test_keyed_rank_position_bias_and_repeat_parity():
    import importlib.util

    fit = None
    if importlib.util.find_spec("numpy") is not None:
        import arena_fit as fit

    assert ak.chi2_sf(0.0, 3) == 1.0
    assert round(ak.chi2_sf(7.8147, 3), 2) == 0.05
    assert ak.kendall_tau(["r1", "r2", "r3", "r4"], ["r1", "r2", "r3", "r4"]) == 1.0
    assert ak.kendall_tau(["r1", "r2", "r3", "r4"], ["r4", "r3", "r2", "r1"]) == -1.0
    if fit is not None:
        for x2, df in ((0.667, 3), (12.0, 3), (28.667, 3)):
            assert round(ak.chi2_sf(x2, df), 6) == round(fit.chi2_sf(x2, df), 6)
        assert ak.kendall_tau(["r1", "r2", "r3", "r4"], ["r2", "r1", "r4", "r3"]) == fit.kendall_tau(
            ["r1", "r2", "r3", "r4"], ["r2", "r1", "r4", "r3"]
        )

    def _slots(order_roles: list[str]) -> list[dict]:
        return [{"slot": "abcd"[i], "role": r, "clip": f"c-{r}"} for i, r in enumerate(order_roles)]

    # 8 rank-4 trials including 2 cross-sitting/same-sitting repeats (1 identical order, 1 reversed order in skewed case).
    rank_key = {
        "schema": ak.KEY_SCHEMA,
        "name": "rank-keyed",
        "sitting": 2,
        "trials": [
            {"trial": "t001", "kind": "rank", "mood": "calm", "line": 1, "slots": _slots(["r1", "r2", "r3", "r4"])},
            {"trial": "t002", "kind": "rank", "mood": "calm", "line": 2, "slots": _slots(["r2", "r1", "r4", "r3"])},
            {"trial": "t003", "kind": "rank", "mood": "calm", "line": 3, "slots": _slots(["r3", "r4", "r1", "r2"])},
            {"trial": "t004", "kind": "rank", "mood": "calm", "line": 4, "slots": _slots(["r4", "r3", "r2", "r1"])},
            {"trial": "t005", "kind": "rank", "mood": "calm", "line": 5, "slots": _slots(["r1", "r3", "r2", "r4"])},
            {"trial": "t006", "kind": "rank", "mood": "calm", "line": 6, "slots": _slots(["r2", "r4", "r1", "r3"])},
            {
                "trial": "t007",
                "kind": "repeat",
                "mood": "calm",
                "line": 1,
                "slots": _slots(["r4", "r3", "r2", "r1"]),
                "repeat_of": {"name": "rank-keyed", "sitting": 1, "trial": "t001", "slots": ["r1", "r2", "r3", "r4"]},
            },
            {
                "trial": "t008",
                "kind": "repeat",
                "mood": "calm",
                "line": 2,
                "slots": _slots(["r3", "r4", "r1", "r2"]),
                "repeat_of": {"name": "rank-keyed", "sitting": 2, "trial": "t002"},
            },
        ],
    }
    prior = {
        "schema": ak.ANSWERS_SCHEMA,
        "name": "rank-keyed",
        "sitting": 1,
        "saved_at": "test",
        "answers": [{"trial": "t001", "kind": "rank", "heard": True, "order": [0, 1, 2], "marked": True}],
    }
    # Balanced top picks across slots [2, 2, 2, 2] -> chi2=0, p=1.0; both repeats exact tau=1.0, same_top_rate=1.0.
    ans_ok = {
        "schema": ak.ANSWERS_SCHEMA,
        "name": "rank-keyed",
        "sitting": 2,
        "saved_at": "test",
        "answers": [
            {"trial": "t001", "kind": "rank", "heard": True, "order": [0, 1, 2], "marked": True},  # slot 0, r1>r2>r3>r4
            {"trial": "t002", "kind": "rank", "heard": True, "order": [1, 0, 3], "marked": True},  # slot 1, r1>r2>r3>r4
            {"trial": "t003", "kind": "rank", "heard": True, "order": [2, 3, 0], "marked": True},  # slot 2, r1>r2>r3>r4
            {"trial": "t004", "kind": "rank", "heard": True, "order": [3, 2, 1], "marked": True},  # slot 3, r1>r2>r3>r4
            {"trial": "t005", "kind": "rank", "heard": True, "order": [0, 2, 1], "marked": True},  # slot 0, r1>r2>r3>r4
            {"trial": "t006", "kind": "rank", "heard": True, "order": [1, 2, 0], "marked": True},  # slot 1, r4>r1>r2>r3
            {"trial": "t007", "kind": "rank", "heard": True, "order": [3, 2, 1], "marked": True},  # slot 3, r1>r2>r3>r4 (matches prior t001)
            {"trial": "t008", "kind": "rank", "heard": True, "order": [2, 3, 0], "marked": True},  # slot 2, r1>r2>r3>r4 (matches s2 t002)
        ],
    }
    dec_ok = ak.decode(rank_key, ans_ok, [prior])
    s_ok = dec_ok["summary"]
    assert s_ok["rank_position"] == {"top_pick_by_slot": [2, 2, 2, 2], "chi2": 0.0, "df": 3, "p": 1.0}
    assert s_ok["rank_repeats"] == {"n": 2, "mean_tau": 1.0, "same_top": 2, "same_top_rate": 1.0}

    # Skewed slot-0-only picks [8, 0, 0, 0] -> chi2=24, p=0.0; both repeats reversed -> mean_tau=-1.0, same_top=0.
    ans_bad = {
        **ans_ok,
        "answers": [
            {"trial": f"t{i:03d}", "kind": "rank", "heard": True, "order": [0, 1, 2], "marked": True}
            for i in range(1, 9)
        ],
    }
    dec_bad = ak.decode(rank_key, ans_bad, [prior])
    s_bad = dec_bad["summary"]
    assert s_bad["rank_position"]["top_pick_by_slot"] == [8, 0, 0, 0]
    assert s_bad["rank_position"]["chi2"] == 24.0 and s_bad["rank_position"]["p"] < 0.001
    assert s_bad["rank_repeats"]["n"] == 2 and s_bad["rank_repeats"]["same_top_rate"] == 0.0
    assert s_bad["rank_repeats"]["mean_tau"] < 0.0


def test_e2e_rank_parity_arena_score_vs_arena_key_decode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    pytest.importorskip("numpy")

    manifest_p = arena.demo(tmp_path / "demo", entrants=4, lines=3)
    sets_p = tmp_path / "sets.json"
    assert (
        arena.main(
            [
                "generate",
                str(manifest_p),
                "--out",
                str(sets_p),
                "--pairs",
                "0",
                "--ranks",
                "6",
                "--rank-size",
                "4",
                "--repeats",
                "2",
                "--per-sitting",
                "12",
                "--max-listens",
                "0",
                "--seed",
                "11",
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    sets_doc = json.loads(sets_p.read_text(encoding="utf-8"))
    assert sets_doc["sittings"] == 1
    assert all(t["kind"] == "rank" for t in sets_doc["trials"])
    assert sum(1 for t in sets_doc["trials"] if t.get("repeat_of")) == 2

    pages_dir = tmp_path / "pages"
    assert (
        arena.main(
            [
                "page",
                str(sets_p),
                "--out-dir",
                str(pages_dir),
                "--no-repeat-catch",
                "--max-listens",
                "0",
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    key_p = arena.key_path_for(pages_dir / f"{sets_doc['name']}-s1.html")
    assert key_p.is_file()

    strengths_p = tmp_path / "strengths.json"
    strengths_p.write_text(
        json.dumps({"e01": 2.4, "e02": 1.1, "e03": -0.4, "e04": -1.9}) + "\n",
        encoding="utf-8",
    )
    raw_ans_p = tmp_path / "sim_raw.json"
    assert (
        arena.main(
            [
                "simulate",
                str(sets_p),
                "--strengths",
                str(strengths_p),
                "--out",
                str(raw_ans_p),
                "--seed",
                "19",
                "--left-bias",
                "0.35",
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    raw_ans = json.loads(raw_ans_p.read_text(encoding="utf-8"))
    s1_ans_p = tmp_path / "sim_s1.json"
    s1_ans = {
        **raw_ans,
        "sitting": 1,
        "answers": [{**row, "heard": True} for row in raw_ans["answers"]],
    }
    s1_ans_p.write_text(json.dumps(s1_ans, indent=1) + "\n", encoding="utf-8")

    score_p = tmp_path / "score.json"
    verdicts_p = tmp_path / "verdicts.json"
    assert (
        arena.main(
            [
                "score",
                str(sets_p),
                str(s1_ans_p),
                "--bootstrap",
                "100",
                "--seed",
                "19",
                "--json",
                str(score_p),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    assert ak.main(["decode", str(key_p), str(s1_ans_p), "--out", str(verdicts_p)]) == 0
    _ = capsys.readouterr()

    score_doc = json.loads(score_p.read_text(encoding="utf-8"))
    verdicts_doc = json.loads(verdicts_p.read_text(encoding="utf-8"))

    # Exact parity on rank_position (top_pick_by_slot, chi2, df, p).
    s_rpos = score_doc["position_bias"]["rank"]
    k_rpos = verdicts_doc["summary"]["rank_position"]
    assert k_rpos == s_rpos
    for field in ("top_pick_by_slot", "chi2", "df", "p"):
        assert k_rpos[field] == s_rpos[field]
    assert sum(k_rpos["top_pick_by_slot"]) == len(sets_doc["trials"])

    # Exact parity on rank_repeats (n, mean_tau, same_top, same_top_rate).
    s_rrep = score_doc["consistency"]["ranks"]
    k_rrep = verdicts_doc["summary"]["rank_repeats"]
    assert s_rrep["n"] == k_rrep["n"] == 2
    assert s_rrep["mean_tau"] == k_rrep["mean_tau"]
    assert s_rrep["same_top"] == k_rrep["same_top"]
    expected_same_top_rate = round(s_rrep["same_top"] / s_rrep["n"], 4)
    assert k_rrep["same_top_rate"] == expected_same_top_rate


def test_e2e_multi_sitting_cross_key_parity_arena_score_vs_arena_key_decode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """Multi-sitting (sittings >= 2) mixed pair+rank E2E parity: arena.score vs arena_key.decode --prior."""
    pytest.importorskip("numpy")

    manifest_p = arena.demo(tmp_path / "demo_ms", entrants=4, lines=3)
    sets_p = tmp_path / "sets_ms.json"
    assert (
        arena.main(
            [
                "generate",
                str(manifest_p),
                "--out",
                str(sets_p),
                "--pairs",
                "4",
                "--ranks",
                "4",
                "--rank-size",
                "4",
                "--repeats",
                "4",
                "--per-sitting",
                "8",
                "--max-listens",
                "0",
                "--seed",
                "5",
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    sets_doc = json.loads(sets_p.read_text(encoding="utf-8"))
    assert sets_doc["sittings"] == 2
    by_id = {t["id"]: t for t in sets_doc["trials"]}
    s1_trials = [t for t in sets_doc["trials"] if t["sitting"] == 1]
    s2_trials = [t for t in sets_doc["trials"] if t["sitting"] == 2]
    assert any(t["kind"] == "pair" for t in s1_trials) and any(t["kind"] == "rank" for t in s1_trials)
    assert any(t["kind"] == "pair" for t in s2_trials) and any(t["kind"] == "rank" for t in s2_trials)

    # Ensure sitting 2 has at least one cross-sitting pair repeat AND at least one cross-sitting rank repeat from sitting 1.
    cross_pair_reps = [
        t for t in s2_trials if t["kind"] == "pair" and t.get("repeat_of") and by_id[t["repeat_of"]]["sitting"] == 1
    ]
    cross_rank_reps = [
        t for t in s2_trials if t["kind"] == "rank" and t.get("repeat_of") and by_id[t["repeat_of"]]["sitting"] == 1
    ]
    assert cross_pair_reps and cross_rank_reps, "seed 5 must yield both pair and rank cross-sitting repeats"
    assert all(t["sitting"] == 2 and by_id[t["repeat_of"]]["sitting"] == 1 for t in sets_doc["trials"] if t.get("repeat_of"))

    pages_dir = tmp_path / "pages_ms"
    assert (
        arena.main(
            [
                "page",
                str(sets_p),
                "--out-dir",
                str(pages_dir),
                "--no-repeat-catch",
                "--max-listens",
                "0",
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    key_s1 = arena.key_path_for(pages_dir / f"{sets_doc['name']}-s1.html")
    key_s2 = arena.key_path_for(pages_dir / f"{sets_doc['name']}-s2.html")
    assert key_s1.is_file() and key_s2.is_file()

    strengths_p = tmp_path / "strengths_ms.json"
    strengths_p.write_text(
        json.dumps({"e01": 2.2, "e02": 0.9, "e03": -0.6, "e04": -2.0}) + "\n",
        encoding="utf-8",
    )
    raw_ans_p = tmp_path / "sim_ms_raw.json"
    assert (
        arena.main(
            [
                "simulate",
                str(sets_p),
                "--strengths",
                str(strengths_p),
                "--out",
                str(raw_ans_p),
                "--seed",
                "23",
                "--left-bias",
                "0.3",
                "--tie-margin",
                "0.15",
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    raw_ans = json.loads(raw_ans_p.read_text(encoding="utf-8"))
    s1_ids = {t["id"] for t in s1_trials}
    s2_ids = {t["id"] for t in s2_trials}
    s1_ans_p = tmp_path / "sim_ms_s1.json"
    s2_ans_p = tmp_path / "sim_ms_s2.json"
    for sit_num, sit_ids, dest in ((1, s1_ids, s1_ans_p), (2, s2_ids, s2_ans_p)):
        sit_doc = {
            **raw_ans,
            "sitting": sit_num,
            "answers": [{**row, "heard": True} for row in raw_ans["answers"] if row["trial"] in sit_ids],
        }
        dest.write_text(json.dumps(sit_doc, indent=1) + "\n", encoding="utf-8")

    score_all_p = tmp_path / "score_all.json"
    score_s1_p = tmp_path / "score_s1.json"
    score_s2_p = tmp_path / "score_s2.json"
    verdicts_s1_p = tmp_path / "verdicts_s1.json"
    verdicts_s2_p = tmp_path / "verdicts_s2.json"

    assert arena.main(["score", str(sets_p), str(s1_ans_p), str(s2_ans_p), "--bootstrap", "80", "--seed", "23", "--json", str(score_all_p)]) == 0
    _ = capsys.readouterr()
    assert arena.main(["score", str(sets_p), str(s1_ans_p), "--bootstrap", "40", "--seed", "23", "--json", str(score_s1_p)]) == 0
    _ = capsys.readouterr()
    assert arena.main(["score", str(sets_p), str(s2_ans_p), "--bootstrap", "40", "--seed", "23", "--json", str(score_s2_p)]) == 0
    _ = capsys.readouterr()
    assert ak.main(["decode", str(key_s1), str(s1_ans_p), "--out", str(verdicts_s1_p)]) == 0
    _ = capsys.readouterr()
    assert ak.main(["decode", str(key_s2), str(s2_ans_p), "--prior", str(s1_ans_p), "--out", str(verdicts_s2_p)]) == 0
    _ = capsys.readouterr()

    score_all = json.loads(score_all_p.read_text(encoding="utf-8"))
    score_s1 = json.loads(score_s1_p.read_text(encoding="utf-8"))
    score_s2 = json.loads(score_s2_p.read_text(encoding="utf-8"))
    verdicts_s1 = json.loads(verdicts_s1_p.read_text(encoding="utf-8"))
    verdicts_s2 = json.loads(verdicts_s2_p.read_text(encoding="utf-8"))

    # 1. Per-sitting exact parity on pair position & rank_position (top_pick_by_slot, chi2, df, p).
    for sc, vd in ((score_s1, verdicts_s1), (score_s2, verdicts_s2)):
        assert vd["summary"]["rank_position"] == sc["position_bias"]["rank"]
        sp = sc["position_bias"]["pair"]
        kp = vd["summary"]["position"]
        assert kp["to_a"] == sp["left"] and kp["to_b"] == sp["right"] and kp["decisive"] == sp["left"] + sp["right"]
        if kp["decisive"] > 0:
            assert kp["p_two_sided"] == sp["p_two_sided"]

    # 2. Combined multi-sitting position totals match sum of decoded sittings.
    all_pair_pb = score_all["position_bias"]["pair"]
    comb_to_a = verdicts_s1["summary"]["position"]["to_a"] + verdicts_s2["summary"]["position"]["to_a"]
    comb_to_b = verdicts_s1["summary"]["position"]["to_b"] + verdicts_s2["summary"]["position"]["to_b"]
    assert all_pair_pb["left"] == comb_to_a and all_pair_pb["right"] == comb_to_b
    assert all_pair_pb["p_two_sided"] == round(ak.binom_two_sided(comb_to_a, comb_to_a + comb_to_b), 4)

    all_rank_pb = score_all["position_bias"]["rank"]
    comb_slots = [
        a + b
        for a, b in zip(
            verdicts_s1["summary"]["rank_position"]["top_pick_by_slot"],
            verdicts_s2["summary"]["rank_position"]["top_pick_by_slot"],
            strict=True,
        )
    ]
    assert all_rank_pb["top_pick_by_slot"] == comb_slots

    # 3. Cross-sitting repeat parity (pairs + ranks) via --prior vs arena.score over both sittings.
    sc_pairs_rep = score_all["consistency"]["pairs"]
    vk_pairs_rep = verdicts_s2["summary"]["repeats"]
    assert sc_pairs_rep["n"] == len(cross_pair_reps) >= 1
    assert sum(vk_pairs_rep.get(k, 0) for k in ("agree", "half", "flip")) == sc_pairs_rep["n"]
    for bucket in ("agree", "half", "flip"):
        assert vk_pairs_rep.get(bucket, 0) == sc_pairs_rep[bucket]

    sc_ranks_rep = score_all["consistency"]["ranks"]
    vk_ranks_rep = verdicts_s2["summary"]["rank_repeats"]
    assert sc_ranks_rep["n"] == vk_ranks_rep["n"] == len(cross_rank_reps) >= 1
    assert vk_ranks_rep["mean_tau"] == sc_ranks_rep["mean_tau"]
    assert vk_ranks_rep["same_top"] == sc_ranks_rep["same_top"]
    assert vk_ranks_rep["same_top_rate"] == round(sc_ranks_rep["same_top"] / sc_ranks_rep["n"], 4)
