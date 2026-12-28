# analysis: what is wrong at a render's edges, and speech encoders in numpy

Run the scripts from the repository's root. Each prints its options with `--help`.

## The files a run holds

`head.py` and `events.py gate` work on a run folder that you make:

```
RUN/
  renders/<id>.wav     the renders, 16-bit PCM
  gates.jsonl          one JSON object a line, one line a render
```

`gates.jsonl` needs only an `id`, the WAV's name without `.wav`. A `gate` field names the check that already failed the
render, or is `null`. Other fields are kept. These tools add columns to the file and never create it; a missing file is
an error (exit 2). To start one for a folder of renders:

```sh
python -c 'import json, pathlib, sys
for p in sorted(pathlib.Path(sys.argv[1], "renders").glob("*.wav")): print(json.dumps({"id": p.stem, "gate": None}))' RUN > RUN/gates.jsonl
```

## `head/head.py`: sound before the first word

```sh
python analysis/head/head.py gate RUN                          # by energy alone
python analysis/head/head.py words ALIGNED.jsonl WORDS.jsonl    # the first word's start, from an aligner's rows
python analysis/head/head.py gate RUN --words WORDS.jsonl
python analysis/head/head.py trim RUN --words WORDS.jsonl --out RUN/trimmed
```

No aligner is included. `WORDS.jsonl` holds one `{"id": "take01", "t_w1": 0.42}` a line, the start of the first word in
seconds, and you can write it yourself. `words` makes it from rows shaped
`{"id": "take01", "words_list": ["Hello", ...], "soft_ms": [420.0, ...]}`, where `soft_ms` starts with the first word's
start in milliseconds.

`gate` adds `t_w1`, `head_s`, `head_rel_db`, `head_arm` and `head_contamination` to each row, and sets `gate` to `"head"`
on a flagged row that no other check had failed. It prints how many renders it measured: 0 means that no `id` matched a
file in `renders/`. Without a word's start it flags only a sound under 150 ms that a gap of 120 ms or more follows.

`trim` writes a copy of each flagged render, cut to where the line begins.

## `events/events.py`: breaths, clicks and open cuts

`MODEL_DIR` holds the Surround Sound tagger's files, which you download (see the main README): `model.safetensors`,
`config.json`, `thresholds.json` and `thresholds_sensitive.json`.

```sh
python analysis/events/events.py tag MODEL_DIR RUN/renders --out TAGS.jsonl
python analysis/events/events.py gate RUN MODEL_DIR --engine 0.6b
python analysis/events/events.py clips MODEL_DIR RUN/renders --out FLAGS.jsonl
python analysis/events/events.py calibrate --pos BAD.jsonl --neg CLEAN.jsonl --out REPORT.json
```

- `tag` writes one row a clip: `id`, `file`, and what was heard at its head and tail.
- `gate` adds `nv_*` columns to `RUN/gates.jsonl`. `--engine 0.6b` refuses a render over the thresholds (`gate` becomes
  `"nv_edge"`); `--engine 1.7b` only warns. The names are the two Qwen3-TTS sizes the rule was set on. For another
  engine, pick the behavior you want and pass your own `--head-p` and `--tail-p`.
- `calibrate` finds those two numbers from `tag` rows of bad and clean renders. It fits on half of the
  lines and tests on the other half, so every `id` must carry its line's number as `-l<number>` (`calm-l3-s1`), and both
  files need odd and even lines.
- `clips` flags recordings that start or end with a breath, a click or a cut sound.

## `probe/`: speech encoders

`probe_host.py` downloads a model at a pinned revision, checks its SHA-256 and writes embeddings with the numpy ports in
`encoders.py` and `whisper_enc.py`. Start with `python analysis/probe/probe_host.py --help`.
