# Haru

[Model](https://huggingface.co/higurashi-ai/Haru-4B) ·
[Technical blog](https://blog.higurashi.ai/melte/haru4b/) ·
[Technical blog (Japanese)](https://blog.higurashi.ai/melte/haru4b-ja/)

Haru is a low-latency and multilingual full-duplex spoken dialogue model: it
listens and speaks at the same time, the way people do on a phone call. This
repository contains the inference code for **Haru-4B**, a pretrained base
model, with three implementations and a web demo.

- **Native full-duplex at 7.5 Hz.** Every 133 ms the model takes one frame of
  the user's audio and produces one frame of its own audio and text. User
  audio, model audio and model text are summed into a single position of the
  language model, so listening and speaking never wait for each other.
- **Continuous audio, one sampling step.** Audio is a 64-dimensional latent
  per frame. A small MLP head with MeanFlow sampling produces it in one step
  from the language model's hidden state; there is no separate audio
  transformer and there are no discrete audio tokens.
- **Character and voice control.** A text card sets the character, a short
  reference clip sets the voice.
- **Multilingual.** English, Spanish, Portuguese, German, French, Chinese,
  Japanese, Russian and Korean.

## How it works

<p align="center">
  <img src="assets/architecture.svg" width="720" alt="Haru-4B architecture: in every 133 ms frame, the user's speech latent, the model's previous text token and its previous speech latent are summed into one position of the language model, whose output predicts the next text token and the next speech latent.">
</p>

- The **text stream** carries the model's words in chunks. Frames without text
  hold a padding token, and an end-of-padding token on the frame before the
  model starts to speak.
- The **audio codec** is the causal VibeVoice acoustic tokenizer: 24 kHz audio
  to and from one latent per 3200 samples.
- The **prompt** is the character card as a system turn, followed by the voice
  reference as audio on the model's stream.

## Repository

| Directory | What it is |
| --- | --- |
| [`haru/`](haru/) | PyTorch implementation, web demo server, offline inference |
| [`haru_mlx/`](haru_mlx/) | MLX implementation for Apple silicon, with a native macOS app |
| [`haru_vllm/`](haru_vllm/) | Plugin that serves Haru with [vLLM-Omni](https://github.com/vllm-project/vllm-omni) |
| [`client/`](client/) | Web client of the demo (React); a built copy ships inside `haru` |

All three read the same checkpoint,
[`higurashi-ai/Haru-4B`](https://huggingface.co/higurashi-ai/Haru-4B).

## Quick start

With an NVIDIA GPU (about 12 GB of memory):

```bash
pip install -e ./haru
python -m haru.server --hf-repo higurashi-ai/Haru-4B
```

Open <http://localhost:8998>, pick a character, give the model a voice, and
talk. A browser only gives a page microphone access on `localhost` or over
HTTPS.

For low latency, we recommend wired headphones and a wired microphone.
Bluetooth devices add 100 ms or more.

To let someone else try it, add `--share` (`pip install -e "./haru[share]"`): the
server prints a public HTTPS link that tunnels to it. Anyone with the link can
use the demo, and the traffic passes through Gradio's share servers.

**Bring your own voice.** Haru ships without voice clips. In the demo, upload
or record a clip of the voice the model should speak with: one speaker, 3
seconds to 3 minutes, clean speech. In Python, pass it as `reference`. Only
use voices you have the right to use.

To give the demo a default voice, save a clip as
`haru/haru/assets/voices/<language>.flac` (`en.flac`, `ja.flac`, ...) and
restart the server: the demo then offers it as the default voice of that
language. Without the file, the demo does not show the option.

On a Mac with Apple silicon, build the native app (see
[`haru_mlx/swift`](haru_mlx/swift/README.md)):

```bash
cd haru_mlx
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
cd swift && ./build_app.sh        # then open build/Haru.app
```

## Python

```python
from haru import DuplexSession, HaruModel
from haru.audio import load_audio, prepare_reference

model = HaruModel.from_pretrained("higurashi-ai/Haru-4B")
voice = prepare_reference(load_audio("voice.wav"))
session = DuplexSession(model, system_prompt=card, reference=voice)

frame = session.start()                  # the model's first 133 ms: frame.audio, frame.text
while not frame.done:
    frame = session.step(user_audio)     # 3200 samples at 24 kHz in, 3200 out
```

The model is one frame ahead of the user: `start()` returns frame 0, and each
`step()` with user frame `k` returns model frame `k + 1`.

### The system prompt

Haru reads its character from a card with a fixed layout. Build one with `render_card`:

```python
from haru.prompt import card_templates, render_card

card = render_card(
    {
        "persona": "Haru is a 29-year-old nurse in Denver. She is warm, chatty and laughs easily.",
        "name": "Haru",
        "gender": "female",
        "other_name": "Sam",
        "relationship": "Old friends from high school.",
        "situation": "A phone call to catch up after a long time.",
    },
    card_templates()["templates"]["en"],
)
```

### Offline

```bash
haru-inference user.wav reply.wav --reference voice.wav --system-prompt "$(cat card.txt)" --stereo
```

## Serving with vLLM-Omni

For many concurrent conversations and the lowest latency on a GPU server, see
[`haru_vllm/`](haru_vllm/). The web demo can use it as its engine:

```bash
python -m haru.server --backend vllm --vllm-url http://localhost:8000
```

## Custom kernels

The hot paths of a frame have hand-written kernels, alongside plain
implementations that give the same results:

| Where | Kernel | What it speeds up |
| --- | --- | --- |
| `haru` (NVIDIA GPUs) | [Triton](https://github.com/triton-lang/triton) kernels replayed from CUDA graphs ([`haru/haru/codec_triton`](haru/haru/codec_triton)) | The audio codec: about 0.7 ms instead of 6 ms to encode or decode a frame. Opt-in with `DuplexConfig(codec_backend="triton")` or `--codec-backend triton` |
| `haru_vllm` | The same Triton codec, used automatically | Audio encode and decode inside the engine step |
| `haru_mlx` (Apple silicon) | Metal kernels ([`gated_delta.py`](haru_mlx/haru_mlx/models/gated_delta.py), [`vibevoice_codec.py`](haru_mlx/haru_mlx/models/vibevoice_codec.py)) | The Gated DeltaNet recurrence of the language model and the depthwise convolutions of the codec |

## Limitations

Haru-4B is a pretrained base model, released for research. It holds a natural
conversation, but it is not a reliable source of facts and does not follow
instructions the way an assistant does. It can imitate the voice of a
reference clip; only use voices you have the right to use.

## License

The code and the Haru-4B weights are released under the Apache License 2.0.
See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for the third-party work
they include.

## Acknowledgments

Haru builds on the work of many open-source projects. We are grateful to their
authors and communities.

- [Qwen](https://github.com/QwenLM) — the Qwen3.5 language model that Haru-4B
  starts from.
- [VibeVoice](https://github.com/microsoft/VibeVoice) — the causal acoustic
  tokenizer Haru uses as its audio codec, and the idea of next-latent
  generation at 7.5 Hz.
- [Moshi](https://github.com/kyutai-labs/moshi) — the pioneering full-duplex
  speech model. Our web client is derived from the Moshi web client.
- [Improved MeanFlow](https://github.com/Lyy-iiis/imeanflow) — the one-step
  generative modeling framework behind the audio head.
- [vLLM](https://github.com/vllm-project/vllm) and
  [vLLM-Omni](https://github.com/vllm-project/vllm-omni) — the serving engine
  and its full-duplex realtime framework, which `haru_vllm` plugs into.
- [MLX](https://github.com/ml-explore/mlx),
  [mlx-lm](https://github.com/ml-explore/mlx-lm) and
  [mlx-audio](https://github.com/Blaizzy/mlx-audio) — the array framework and
  the model code `haru_mlx` builds on.
## Native voice on a Mac (haru_mlx)

Walkie-talkie half-duplex: you speak a turn, the server transcribes it, and
only a transcript **with words** reaches the model — noise can never start a
conversation. The reply is streamed to the speakers; then it listens again.

```bash
make verify                 # tests + import/assets check, the gate before a commit
make client-build           # rebuild the Swift CLI client
GATE_URL=http://127.0.0.1:8091 ./talk.sh
```

The server runs with cwd = `$HOME`, **not** the repo root: from the repo root
Python imports `haru_mlx/` as a namespace package and `assets/` silently
vanish (this bit the server, the probes, and pytest alike — `make test` runs
everything from the package root so it cannot come back).

### Debugging a running server

| Hook | Effect |
| --- | --- |
| `kill -USR1 <pid>` | dumps every thread's Python stack into the server log, keeps running |
| `kill -USR2 <pid>` | same dump to `/tmp/haru-stacks.txt` |
| `CHAIN_VERBOSE=1 ./talk.sh` | logs DEBUG too (every message on the socket) |
| `voice-server.log.1` | the previous session's log, kept for comparison |

Session logs: `voice-server.log` (current), one generation old in
`.1`. The chain's log carries each turn as one line — `turn: asr 0.50s
brain 2.80s first-audio 1.10s total 5.20s | du: … | günther: …` — plus the
search query and the drop line when the ear heard no words (a silent swallow
once hid a sample-rate bug for a whole session). The retired `--native`
server keeps its old, longer log style.

`./talk.sh --debug` additionally shows the microphone trigger numbers when a
turn opens (or set `FLUXIBRI_DEBUG=1`). Without it the household terminal
only shows the transcript, the answer, and the power status.

Two external facts worth knowing: Parakeet ASR returns empty text on CPU
(the GPU stays the default; a turn is capped at 15 s so its slice stays
bounded), and a concurrent GPU tenant (e.g. another MLX speech app) doubles
warm-up time and stretches transcription to 10x — close it before testing.

### Talking too quietly

The mic detector starts a turn at 0.015 RMS (speech a metre from a MacBook
mic is 0.01–0.03; 0.05 missed quiet voices, live 2026-12-01), and the
server knows the rest: a committed turn is boosted to 0.10 RMS (max 8x) before
ASR and the model hear it, so a quiet sentence transcribes whole instead of
fraying into fragments that made the model drift into podcast openings.
For testing without a mic, `scripts/voice_probe.py` in the fluxibri_core
repo drives the server directly and saves the spoken reply as a wav you can
play back with `afplay`.

## The split chain: `python -m haru_mlx.guenther`

The end-to-end speech model left the path (fluxibri_core/docs/decisions.md,
"the voice chain splits", 2026-12-01). The same Swift client now talks to a
worker pipeline: Vosk ASR (Pi :8086) → gate-routed brain → tiny-voca-de TTS
(Pi :8085). One spoken turn measured 0.5 s ear, 2.8 s brain, 3.4 s mouth —
9.2 s of answer audio, no model on this machine at all.
