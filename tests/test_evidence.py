"""The evidence contract: a plan frozen before any render, and exact coverage after.

A bake or a listen result is refused when its observations do not match the frozen candidate x prompt x seed plan
exactly: a failed render stays in the denominator, a dropped one is a refusal, an unplanned one is a refusal.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from voicetune import evidence


def _rows() -> list[dict]:
    rows = []
    for voice in ("voice-a", "voice-b"):
        for mood in ("happy", "tired"):
            for line in (1, 2, 3):
                for seed in (1, 2):
                    rows.append(
                        {
                            "id": f"t-{voice}-{mood}-l{line:03d}-s{seed:03d}",
                            "kind": "teacher",
                            "voice": voice,
                            "mood": mood,
                            "line": line,
                            "seed": seed,
                            "text": f"Synthetic line {line}.",
                        }
                    )
    return rows


def _obs(rows: list[dict], failed: set[str] = frozenset()) -> list[dict]:
    return [{"id": r["id"], **({"error": "cuda oom"} if r["id"] in failed else {})} for r in rows]


def test_the_file_runs_with_only_its_io_helper_beside_it(tmp_path: Path) -> None:
    src = Path(evidence.__file__).parent
    pkg = tmp_path / "host" / "voicetune"
    pkg.mkdir(parents=True)
    for name in ("evidence.py", "_safe_io.py"):  # the two files the docstring names
        (pkg / name).write_bytes((src / name).read_bytes())
    run = tmp_path / "run"
    run.mkdir()
    (run / "plan-render.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _rows()))
    got = subprocess.run(
        [sys.executable, "-S", str(pkg / "evidence.py"), str(run), "freeze"], capture_output=True, text=True, cwd=tmp_path
    )
    assert got.returncode == 0, got.stderr
    assert "voicetune/_safe_io.py" in (evidence.__doc__ or "")


def test_an_unfrozen_plans_refusal_names_a_command_that_runs(tmp_path: Path) -> None:
    (tmp_path / "plan-render.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _rows()))
    with pytest.raises(evidence.PlanError) as err:
        evidence.check_file(tmp_path)
    words = str(err.value).split("(", 1)[1].split(")", 1)[0].split()
    assert words == ["python", "-m", "voicetune.evidence", "RUN", "freeze"]
    argv = [str(tmp_path) if w == "RUN" else w for w in words[1:]]
    root = Path(evidence.__file__).parents[1]
    got = subprocess.run([sys.executable, *argv], capture_output=True, text=True, cwd=root)
    assert got.returncode == 0, got.stderr


def test_freeze_hashes_the_plan_and_keeps_no_line_text() -> None:
    plan = evidence.freeze(_rows())
    assert plan["schema"] == "voicetune-frozen-plan/1"
    assert plan["planned"] == 24
    assert len(plan["plan_sha256"]) == 64
    assert plan["candidates"] == {"voice-a|happy": 6, "voice-a|tired": 6, "voice-b|happy": 6, "voice-b|tired": 6}
    assert "Synthetic" not in json.dumps(plan)
    # the hash is over the cells, not their order
    assert evidence.freeze(list(reversed(_rows())))["plan_sha256"] == plan["plan_sha256"]
    changed = _rows()
    changed[0]["seed"] = 9
    assert evidence.freeze(changed)["plan_sha256"] != plan["plan_sha256"]


def test_freeze_refuses_a_cell_planned_twice() -> None:
    rows = _rows()
    twin = {**rows[0], "id": "another-id"}
    with pytest.raises(evidence.PlanError, match="planned twice"):
        evidence.freeze([*rows, twin])
    with pytest.raises(evidence.PlanError, match="id .* twice"):
        evidence.freeze([*rows, rows[0]])


def test_coverage_passes_only_when_every_planned_cell_is_observed_once() -> None:
    rows = _rows()
    plan = evidence.freeze(rows)
    report = evidence.check(plan, _obs(rows))
    assert report["ok"] is True
    assert (report["planned"], report["observed"], report["failed"]) == (24, 24, 0)


def test_a_failed_render_stays_in_the_denominator() -> None:
    rows = _rows()
    plan = evidence.freeze(rows)
    failed = {rows[0]["id"], rows[1]["id"]}
    report = evidence.check(plan, _obs(rows, failed))
    assert report["ok"] is True
    assert report["failed"] == 2
    cell = report["candidates"]["voice-a|happy"]
    assert cell == {"planned": 6, "ok": 4, "failed": 2}


def test_a_dropped_render_is_refused_and_named() -> None:
    rows = _rows()
    plan = evidence.freeze(rows)
    report = evidence.check(plan, _obs(rows[1:]))
    assert report["ok"] is False
    assert report["missing"] == [rows[0]["id"]]


def test_an_unplanned_or_repeated_observation_is_refused() -> None:
    rows = _rows()
    plan = evidence.freeze(rows)
    extra = evidence.check(plan, [*_obs(rows), {"id": "t-voice-c-happy-l001-s001"}])
    assert extra["ok"] is False and extra["unplanned"] == ["t-voice-c-happy-l001-s001"]
    twice = evidence.check(plan, [*_obs(rows), {"id": rows[0]["id"]}])
    assert twice["ok"] is False and twice["repeated"] == [rows[0]["id"]]


def test_an_attempt_log_keeps_the_last_attempt_and_counts_the_retries() -> None:
    rows = _rows()
    plan = evidence.freeze(rows)
    log = [{"id": rows[0]["id"], "error": "preempted"}, *_obs(rows)]
    report = evidence.check(plan, log, attempts=True)
    assert report["ok"] is True
    assert (report["failed"], report["retried"]) == (0, 1)


def test_an_observation_that_disagrees_with_its_planned_cell_is_refused() -> None:
    rows = _rows()
    plan = evidence.freeze(rows)
    obs = _obs(rows)
    obs[0] = {**obs[0], "seed": 7}
    report = evidence.check(plan, obs)
    assert report["ok"] is False and report["mismatched"] == [rows[0]["id"]]


def test_line_kinds_are_frozen_and_keep_their_own_denominator() -> None:
    rows = [{**r, "bucket": "numbers" if r["line"] == 1 else "plain"} for r in _rows()]
    plan = evidence.freeze(rows)
    assert plan["buckets"] == {"numbers": 8, "plain": 16}
    assert plan["plan_sha256"] != evidence.freeze(_rows())["plan_sha256"]
    failed = {r["id"] for r in rows if r["line"] == 1 and r["voice"] == "voice-a"}
    report = evidence.check(plan, _obs(rows, failed))
    assert report["buckets"] == {
        "numbers": {"planned": 8, "ok": 4, "failed": 4},
        "plain": {"planned": 16, "ok": 16, "failed": 0},
    }


def test_the_file_runs_alone_on_a_bake_host(tmp_path) -> None:
    import subprocess
    import sys

    rows = _rows()
    (tmp_path / "plan-render.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    tool = Path(evidence.__file__)
    run = [sys.executable, "-I", str(tool), str(tmp_path)]
    assert subprocess.run([*run, "freeze"], check=False, cwd=tmp_path).returncode == 0
    (tmp_path / "renders").mkdir()
    (tmp_path / "renders" / "manifest.jsonl").write_text("".join(json.dumps(o) + "\n" for o in _obs(rows[1:])))
    assert subprocess.run([*run, "freeze"], check=False, cwd=tmp_path).returncode == 0  # unchanged: a resume
    assert subprocess.run([*run, "check"], check=False, cwd=tmp_path, capture_output=True).returncode == 1


def test_pick_and_listen_lines_are_disjoint_by_a_second_hash() -> None:
    lines = [f"Synthetic held-out line {k}." for k in range(40)]
    purposes = [evidence.purpose_of(t) for t in lines]
    assert set(purposes) == {"pick", "listen"}
    assert purposes == [evidence.purpose_of(f"  {t} ") for t in lines]
    rows = [{"id": "p1", "voice": "v", "mood": "m", "line": 1, "seed": 1, "purpose": "pick"}]
    both = [*rows, {"id": "l1", "voice": "v", "mood": "m", "line": 1, "seed": 2, "purpose": "listen"}]
    with pytest.raises(evidence.PlanError, match="pick and listen"):
        evidence.freeze(both)
