# tts-listening

Tools for judging text-to-speech output: blind listening tests you can run from a file, and offline checks that catch
broken renders before anyone has to listen to them. Everything here works on WAV files you already have. Nothing in this
repository synthesizes speech, and no audio, voices or model weights are included.

It is for people who tune or compare text-to-speech voices and want answers they can check: which render listeners
prefer, by how much, and which renders were broken before anyone listened. The tools were first written for Vulpine, a
voice assistant; they stand alone and need nothing from it.

## What is here

| Folder | What it does | Needs |
| --- | --- | --- |
| `arena/` | Blind listening tests. Builds balanced pairs and rank-of-four sets, writes one HTML page per sitting (opened from disk, no server; it plays the `clips/` folder beside it), and scores the exported answers with Bradley-Terry and Plackett-Luce fits, bootstrap intervals, position-bias and repeat-consistency checks. See [arena/README.md](arena/README.md). | standard library; numpy to score |
| `analysis/head/` | Finds sound before a render's first word (a burst, a breath, a click), marks the render in a gates file, and can trim it. See [analysis/README.md](analysis/README.md) for the files it reads. | numpy |
| `analysis/events/` | Reads breaths, lip smacks and open cuts at a clip's edges with a numpy forward pass of the Surround Sound event tagger, plus energy rules that need no model. | numpy; the tagger's weights, downloaded by you |
| `analysis/probe/` | numpy ports of five published speech encoders (two Orange Speaker-wavLM models, the audeering emotion model, HuBERT base and the Whisper large-v3 encoder) with a downloader that checks pinned hashes. | numpy, scipy; the weights, downloaded at run time |
| `voicetune/evidence.py` | Freezes a render plan before rendering, then refuses results that dropped or added a render or changed its seed or line. A repeated render counts as a retry; `--once` refuses it. | standard library |
| `voicetune/head_contamination_gate.py` | A standard-library version of the "sound before the first word" check, for one file, a folder or a manifest of renders. | standard library |
| `voicetune/machine_judge_sentinel.py` | Checks that an automatic judge ranks a deliberately degraded clip below its clean reference, and tags clicks and breaths in the middle of a clip. | standard library |
| `voicetune/mood_separability.py` | Tests whether a table of acoustic measurements can tell a voice's moods apart, leaving one line out at a time. | standard library |
| `voicetune/speaker_identity.py` | Speaker-similarity columns that discount mood and long-term spectrum differences. You supply the embeddings. | numpy |
| `voicetune/listen_export.py` | Writes an ordered list of takes as an FCPXML 1.11 timeline. A Python function, no command. | standard library |

## Setup

Python 3.11 or later. The arena and analysis scripts run from a checkout; only the `voicetune` package installs.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[test]'
pytest
```

The tests use synthetic tones and tiny random-weight models. A few skip themselves: the encoder parity tests when `torch`,
`torchaudio` or `transformers` is not installed, and the page tests when `node` and `happy-dom` are not found.

## Try the listening test

This makes tone clips, so you can see the whole loop with no speech data:

```sh
python arena/arena.py demo out
python arena/arena.py generate out/manifest.json --out out/sets.json --pairs 4 --ranks 2 --repeats 2 --seed 1
python arena/arena.py page out/sets.json --out-dir out/pages --date 20260101
```

Open the page for sitting 1 in `out/pages/`, answer, and press Export. A page plays its clips from the `clips/` folder
beside it, so to send one to a listener, send the whole `out/pages/` folder. Then score the exported file:

```sh
python arena/arena.py score out/sets.json ANSWERS.json --bootstrap 1000 --json out/score.json
```

`arena.py page` also writes a private key file for each sitting, in `out/pages-keys/`. Keep that folder away from the
listener: a key says which clip is which. A page also repeats one of its pairs with the sides swapped. That repeat is in the key file and not in `sets.json`, so
`score` counts it under `not_used`; read it with `arena_key.py`:

```sh
python arena/arena_key.py decode out/pages-keys/demo-arena-s1.key.json ANSWERS.json
```

## Check your renders

```sh
# sound before the first word: one file, or a folder or manifest of renders
python -m voicetune.head_contamination_gate check take.wav
python -m voicetune.head_contamination_gate audit renders/

# clicks and breaths in the middle of a clip
python -m voicetune.machine_judge_sentinel tag-windows take.wav

# freeze RUN/plan-render.jsonl before rendering, check RUN/renders/manifest.jsonl after
python -m voicetune.evidence RUN freeze
python -m voicetune.evidence RUN check          # a second row for an id is a retry
python -m voicetune.evidence RUN check --once   # ... or a refusal
```

A plan row is one JSON object a line with an `id`, `voice`, `mood`, `line` and `seed`.

`head_contamination_gate` finds the first word by energy alone unless you tell it where the word starts. That is a rule
of thumb. It can fail a clip that opens on a soft consonant or has loud room tone, and it can pass a loud sound of about
0.2 s or more before a gap, which it takes for the first word. When you have the word's start time from an aligner or a
transcript, give it: `check take.wav --first-word-onset-s 0.42`, or `first_word_onset_s` in a manifest row.

The tools refuse a path with `..` in it, a symlink, and a path under a symlinked folder.

The thresholds in `analysis/head` and `analysis/events` were fit on renders of Qwen3-TTS (the 0.6B and 1.7B models), on
small samples. Expect to refit them for another engine; `analysis/events/events.py calibrate` does that from labeled
clips.

## Model weights and their licenses

No weights are included. The scripts read or download the published checkpoints, and each keeps its own license. For
HuBERT that is the Hugging Face hub's safetensors conversion of the same weights, since the model's main branch has only
a `pytorch_model.bin`:

| Weights | Used by | License |
| --- | --- | --- |
| Orange Speaker-wavLM-tbr and Speaker-wavLM-pro | `analysis/probe` | CC BY-SA 3.0 |
| audeering wav2vec2-large-robust-12-ft-emotion-msp-dim | `analysis/probe` | CC BY-NC-SA 4.0, non-commercial |
| facebook/hubert-base-ls960 and openai/whisper-large-v3 | `analysis/probe` | Apache-2.0 |
| [Surround Sound event tagger](https://huggingface.co/theboringai-work/surround-sound/tree/82105fd4e7c7b3e96dc0fa8648df26e80f6f879c), revision `82105fd4`, access on request | `analysis/events` | CC BY-NC-SA 4.0, non-commercial |

`analysis/probe` downloads its weights at pinned revisions and checks their SHA-256. The tagger's weights you download
yourself; `events.py` was written against the revision linked above, and it does not check their hash.

`probe_host.py --max-gb`, which stops a run that uses too much memory, works on macOS only. Elsewhere it has no effect.

## Not included

- Speech models, voices, recordings, line lists and the renders the thresholds were fit on.
- The part of the original pipeline that trains and renders voices.
- Any classifier fitted on private recordings.

These tools have been used by one team on English speech, mostly on macOS. Version 0.1.0; file formats can change.

## Privacy

Listening pages, answers and recordings are about people. The scripts write only where you tell them to. Keep those
folders out of git, and get a speaker's consent before you publish anything made with their voice.

## License

Our own code is licensed under either the [Apache License 2.0](LICENSE-APACHE) or the [MIT license](LICENSE-MIT), at your
option. Parts of four files are ported from other projects and keep their upstream license:

| File | Ported from | License |
| --- | --- | --- |
| `analysis/events/events.py` | Surround Sound; torchaudio (its mel filter bank comes from librosa) | Apache-2.0; BSD-2-Clause (ISC) |
| `analysis/probe/encoders.py` | transformers; torchaudio | Apache-2.0; BSD-2-Clause |
| `analysis/probe/whisper_enc.py` | transformers (its mel filter bank comes from torchaudio and librosa) | Apache-2.0 (BSD-2-Clause, ISC) |
| `arena/arena_level.py` | libebur128 | MIT |

[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) has the commits, the copyright lines and the license texts.
