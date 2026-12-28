# arena: a blind preference protocol

The arena asks one question of a listener: **which of these do you prefer for the job?** The job is an
instruction-following assistant voice: timers, weather, answers, read aloud every day. It never asks "which sounds more
sad" or "which has more character". Listening tests that asked that picked readings that sounded more
like the mood (sadder, slower) but were worse as everyday assistant speech. A preference vote measures what the
voice is for.

Two trial kinds, both blind:

- **pair**: two clips of the same line; prefer A, no preference, or prefer B (ternary; a pair heard but left unmarked
  counts as no preference; a pair whose clips were not both played counts as no answer).
- **rank set**: four clips of the same line (`--rank-size`, up to six on the page); rank them best to worst (the
  next-to-last pick fills the last place by itself; a set left unranked is left out of the fit). Key 0 answers
  Same, as on a pair: no preference among them (exported as `same: true`; left out of the fit).

Every clip in a trial reads the same sentence, so the listener compares voices and not texts.

## Files

| File | What it is |
| --- | --- |
| `arena.py` | the CLI: `generate`, `page`, `score`, `simulate`, `demo` |
| `arena_design.py` | the set generator: balanced incomplete blocks, slots, repeats, sittings (standard library) |
| `arena_level.py` | the page's optional level match: BS.1770-4 integrated loudness (or RMS) and gain-only copies (standard library) |
| `arena_fit.py` | Bradley-Terry / Plackett-Luce, bootstrap, the stopping rule, position bias, consistency (numpy) |
| `arena_page.html` | the listen page template: one file per sitting, opened from disk, no server; it plays the clips from the `clips/` folder beside it, so move the two together |
| `arena_key.py` | the listen key and its decoder: an exported answers file plus the page's private key give per-call verdicts (standard library) |
| `arena_plant.py` | the attention call's planted defect: a copy of a take with one audible defect, a 150 ms dropout in speech by default (standard library) |
| `tests/` | pytest over synthetic answers, plus a happy-dom drive of the page (its script is inline in the test) |

## Steps to reproduce

Python 3.11 or later and numpy. Everything below runs on
synthetic tone clips first, so a stranger can try the whole loop without any voice data:

    python3 arena/arena.py demo OUT                                   # OUT/manifest.json + OUT/clips/*.wav (tones)
    python3 arena/arena.py generate OUT/manifest.json --out OUT/sets.json --pairs 4 --ranks 2 --repeats 2 --seed 1
    python3 arena/arena.py page OUT/sets.json --out-dir OUT/pages --date 20261101
    # open OUT/pages/demo-arena-s1.html in a browser, answer, press Export (or simulate a listener:)
    echo '{"e01": 1.5, "e02": 1.0, "e03": 0.5, "e04": 0, "e05": -0.5, "e06": -1}' > OUT/strengths.json
    python3 arena/arena.py simulate OUT/sets.json --strengths OUT/strengths.json --out OUT/answers.json --seed 1
    python3 arena/arena.py score OUT/sets.json OUT/answers.json --bootstrap 1000 --json OUT/score.json

Tests: `uv run --with pytest --with numpy pytest -q arena/tests` (the page drive runs when `node` and happy-dom are
found; set `HAPPY_DOM_PACKAGE_JSON` to a package.json whose `node_modules` holds happy-dom).

For real voices, every file the arena writes (sets, pages, linked clips, answers, scores) belongs in a private
folder, never in git.

`page` writes each page's private key to `OUT/pages-keys/`, beside the pages folder and never inside it: a key says
which clip is which, and the pages folder is what a listener is sent. `--key-dir` names another place. `page` warns when
a key file is in the pages folder.

Paths with `..` in them, symlinks and paths under a symlinked folder are refused.

## The manifest (`voice-tune-arena-manifest/1`)

```json
{
  "schema": "voice-tune-arena-manifest/1",
  "name": "my-arena",
  "question_pair": "optional: overrides the pair question",
  "question_rank": "optional: overrides the rank question",
  "purpose": "optional: the paragraph at the top of every page",
  "entrants": [{"id": "e01", "label": "what the scorer prints", "pool": "optional"}],
  "clips": [{"entrant": "e01", "line": 24, "text": "Sunset is a little after seven tonight.", "path": "renders/x.wav"}]
}
```

A clip path is absolute or relative to the manifest's folder. `pool` keeps trials inside a group (for example one
pool per voice, so variants of one voice meet each other only); without it every entrant can meet every other. Use
opaque entrant ids (`e01`, ...) and keep the meaning in `label`.

## The design

`generate` is greedy and seeded (the same manifest and seed give the same sets):

- **Balance.** Every entrant appears `--pairs` times in pairs and `--ranks` times in rank sets (one more where the
  arithmetic forces it). Two entrants meet as rarely as possible before any two meet twice: an approximate balanced
  incomplete block design. `balance` in the sets file reports appearances, concurrence (how often two entrants met)
  and the slot spread.
- **Lines.** A trial reads the line its members have read least.
- **Order and side.** Each trial takes the display order (A/B, A-D) whose slots its members have had least, ties broken
  at random. That evens the slots out and does not equalize them: an entrant with four pairs can sit on one side once
  and on the other three times. `slot_spread` gives the fewest and the most times any entrant had any slot, zeros
  counted; `score` tests the answers for a side bias.
- **Repeats.** `--repeats` trials come back later in reverse order: in a later sitting when there is more than one,
  else at least four calls after the original. Every trial has the same kind of id, so a repeat is not marked.
- **Sittings.** At most 12 calls a sitting (`--per-sitting`, never more), of even length. `page` adds one repeated pair
  to a sitting that has none, so a sitting that would be full is planned one call shorter. `--no-repeat-catch` on both
  commands plans and builds without that repeat.
- **Blind.** `page` links each clip into `pages/clips/` under a salted hash name. The page holds no entrant id, label,
  source file name or repeat flag; the export holds trial ids and answers only, and `score` joins them to the sets file.
- **Level match** (`page --level-match lufs|rms`, off by default). A louder clip tends to win a preference call, so a page that compares voices can play every clip at one loudness. Each clip is measured (ITU-R BS.1770-4 integrated loudness with K-weighting computed for the clip's own sample rate, or plain RMS), one common target is chosen (`--level-target`, default -23, lowered until no clip's peak passes `--level-ceiling`, default -1 dBFS), and a gain-only copy of each clip is written under its own salted name; the renders are never touched. The sets file gets `level_match`: the method, the target asked and used, and per clip the level before, the gain in dB, the level and peak after, and any clipped samples. Off, the page links the renders as before.

## Keyed pages and the decoder (`arena_key.py`)

A page built by hand for one question (a second sitting, a defect check) rather than by `generate` writes a private
key beside its sets file: per call, the role of the clip on each side (for example `res300` and `live`, or `refused`
and `passed`), a check call's expected answer, and for a repeat the earlier sitting's call and sides. The decoder
turns an exported answers file into per-call verdicts with that key, so nobody decodes A and B by hand:

    python3 arena/arena_key.py decode KEY.json ANSWERS.json [--prior EARLIER_ANSWERS.json] [--out VERDICTS.json]

Each call's verdict is the role of the side picked, `none` for 0 (heard but unmarked counts as 0), `unheard` when a
clip was never played (left out of every tally) or `missing`. A `catch` or `attention` call passes or fails against
its `expect`, and stays out of the mood and position tallies. A repeat is read against `--prior` as agree, half or
flip. A file for another page (schema, name, sitting or a call id) is refused with exit 2. The key's schema is in the
module docstring.

Three page options serve such pages, all off unless the sets file names them: a trial's own `question` (else
`question_pair`), `answer_labels_pair` (the three pair buttons, A side, none, B side, for a question that is not a
preference) and `page --sitting N` (build one sitting's page, so a second sitting keeps its own name, export file and
saved progress).

### The attention call's planted defect (`arena_plant.py`)

An attention call plays a take against a copy of itself with one defect planted; the key gives the copy the
defect's role and the call `expect` = that role:

    python3 arena/arena_plant.py SRC.wav DST.wav [--kind dropout|click] [--at SECONDS] [--ms N]

It prints the key's side for the copy (`role`, `clip`, `source` and the `plant` record) and never writes over a
file. The default is a **150 ms dropout** (silence with 5 ms raised-cosine ramps) inside the first speech at or after
0.35 s. A 3 ms click at 30 ms, in the leading silence, was tried first and was not heard. A dropout takes
out part of a word, so it is heard as a skip at any volume and on any device. It sits after the part of playback a
page's start or a waking output device can swallow. It never raises the peak, so the level match keeps the pair at
one loudness. `--kind click` is a 40 ms damped broadband burst at 0.6 x the take's peak, for a page that asks about
clicks. A dropout under 100 ms or a click under 30 ms is refused: it is too short to work as a check. On a take that
opens on a one-word phrase and a pause, the first 150 ms of speech after 0.35 s can be the second phrase, so a page
that asks only about the start should say "anything wrong" in its attention call's question, or pass `--at`.

## The statistics (`score`)

- **One model for both kinds.** A ranking of k clips is k-1 stages (best of all k, then best of the rest); a pair is a
  ranking of two, so Bradley-Terry is Plackett-Luce with k = 2. A pair answered "no preference" is two half-weight
  stages, one each way. A partial ranking keeps only the stages it states.
- **Fit.** Hunter's MM algorithm (Hunter 2004, Ann. Statist. 32(1)) with a weak prior: every entrant also wins and
  loses once, at weight 0.5, against an anchor of strength 1 (a Beta(0.5, 0.5) prior on its chance of beating the
  anchor), so an entrant that never won stays finite. The fit is the peak of that posterior. Scores are log-strengths
  centered to mean 0. `score` reports the joint fit, Bradley-Terry over pairs alone and Plackett-Luce
  over rank sets alone; when the three disagree on the top, the trial kinds disagree, which is itself a finding.
- **Intervals.** A trial-level bootstrap (`--bootstrap`, default 1000 resamples): 95 % percentile intervals and
  P(best), the share of resamples in which an entrant ranks first. The intervals run narrow on few answers: in
  simulated designs of this size they held the true value 85 to 94 % of the time, so read them as about 90 %.
- **Stopping rule.** The top is *separated* when its P(best) is at least `--stop-p` (0.95) and every entrant was judged
  at least 3 times. Until then `suggest` lists the rivals to put against the top next (P(best) at least 0.05, or an
  interval that overlaps the top's). The intended loop: one sitting, score, and when not separated a follow-up
  manifest of the top and the suggested rivals only.
- **Position bias.** Pairs: the share of decisive answers that went to A, with a Wilson interval and an exact binomial
  test. Rank sets: where the first pick sat, with a chi-square test against uniform.
- **Consistency.** Each repeat against its original: pairs agree (same winner, or both no preference), half (one of
  the two was no preference) or flip; rank sets give Kendall's tau between the two orders and whether the top held.
  With several listeners' files in one `score`, the fit uses every answer, but this check keeps one answer a trial (the
  last file's): score each listener alone to read it.
- **Answers not used.** `not_used` counts what the fit left out and why: `unheard` (a clip was never played),
  `rank_same` and `rank_unmarked`, `anything_else_wrong`, and `not_in_sets`. The last is mostly the repeat `page` adds
  to each sitting by default: it is written to that page's key and not to the sets file, so read it with
  `arena_key.py decode KEY.json ANSWERS.json` (`--no-repeat-catch` leaves it off). An answers file whose name is not
  the sets' name is refused with exit 2.

## What the tests prove

`arena/tests/test_voice_tune_arena.py` plants a known order in a synthetic Plackett-Luce listener and checks that the fit
recovers it (rank correlation above 0.85 for pairs alone, rank sets alone and both), that a clear top is separated and
a flat field is not, that a planted left bias is detected and a fair listener is not flagged, that repeats come back
reversed in a later sitting, that pools never mix, that the design is seeded, and that the page is blind and drives
by keyboard. `arena/tests/test_arena_key.py` checks the decoder (sides to roles, unmarked as
0, unheard left out, check calls, repeat agreement against an earlier sitting, a mismatched file refused) and the
page options in happy-dom (each call's question and the three labels, nothing plays by itself).
`arena/tests/test_arena_plant.py` checks the planted defect on synthetic tones: the default
dropout lands on speech after 0.35 s and silences 150 ms without a click of its own or a higher peak; a 3 ms click
and a 50 ms dropout are refused; the copy's role decodes as a passing attention check.
