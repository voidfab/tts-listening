# Third-party notices

This repository's own code is MIT OR Apache-2.0 ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)). Parts of
four files are ported from other projects. Those parts keep their upstream license, listed here. Everything ported was
changed: rewritten in Python and numpy, for one clip at a time.

Model weights are not in this repository. The [README](README.md#model-weights-and-their-licenses) lists them and their
licenses.

## Surround Sound

- Source: <https://github.com/theboringai-work/surround-sound> at `e6a02a984833a02ee82ff771111be5c8c9917b36`
- License: Apache-2.0 ([LICENSE-APACHE](LICENSE-APACHE)). The upstream repository has no NOTICE file, and its license file
  names no copyright holder. Its citation file names Ayush Kumar Bar and Promila Ghosh as the authors.
- File: `analysis/events/events.py`
- Taken: from `sed/detector.py`, the overlapping-window averaging, the hysteresis runs, the event list and the threshold
  loading; from `sed/model.py`, the log-mel settings and the network's forward pass.

## transformers 4.48.2

- Source: <https://github.com/huggingface/transformers> at `b673c16cad81c71f70903a9a63f5b5f06014aa9e`
- License: Apache-2.0 ([LICENSE-APACHE](LICENSE-APACHE)). The upstream repository has no NOTICE file.
- Copyright 2018- The Hugging Face team. All rights reserved.
- Copyright 2021 The Fairseq Authors, Microsoft Research, and The HuggingFace Inc. team. All rights reserved. (WavLM)
- Copyright 2021 The Fairseq Authors and the HuggingFace Inc. team. All rights reserved. (HuBERT, wav2vec2)
- Copyright 2021 The HuggingFace Inc. team. (the wav2vec2 feature extractor)
- Copyright 2022 The OpenAI Authors and The HuggingFace Inc. team. All rights reserved. (Whisper)
- Copyright 2022 The HuggingFace Inc. team. (the Whisper feature extractor)
- Copyright 2023 The HuggingFace Inc. team and the librosa & torchaudio authors. (`audio_utils.py`)
- Files: `analysis/probe/encoders.py`, `analysis/probe/whisper_enc.py`
- Taken: WavLM's relative-position buckets and gated position bias, the input normalization, the Slaney mel filter bank,
  Whisper's log-mel front end, and the layer order of the WavLM, wav2vec2, HuBERT and Whisper encoders.

## torchaudio 2.6.0

- Source: <https://github.com/pytorch/audio> at `d8831425203385077a03c1d92cfbbe3bf2106008`
- License: BSD-2-Clause, below
- Files: `analysis/events/events.py`, `analysis/probe/encoders.py`, and through transformers `analysis/probe/whisper_enc.py`
- Taken: the mel filter banks and the Hann-windowed sinc resampler.

BSD 2-Clause License

Copyright (c) 2017 Facebook Inc. (Soumith Chintala),
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## librosa

- Source: <https://github.com/librosa/librosa>
- License: ISC, below
- Files: `analysis/events/events.py` and `analysis/probe/whisper_enc.py`, through torchaudio and transformers
- Taken: the triangular mel filter bank, which both of those projects adapted from librosa.

Copyright (c) 2013--2026, librosa development team.

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

## libebur128 1.2.6

- Source: <https://github.com/jiixyj/libebur128> at `67b33abe1558160ed76ada1322329b0e9e058b02`
- License: MIT, below
- File: `arena/arena_level.py`
- Taken: the K-weighting filter's coefficients for any sample rate.

Copyright (c) 2011 Jan Kokemüller

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
