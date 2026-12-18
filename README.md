# pipecat-voiceitt

[Voiceitt](https://voiceitt.com) speech-to-text for [Pipecat](https://github.com/pipecat-ai/pipecat).

Voiceitt recognizes **atypical speech**: speech affected by dysarthria, ALS, cerebral palsy,
Parkinson's, stroke, and other conditions that general-purpose speech recognition handles poorly.
With `VoiceittSTTService`, people with non-standard speech can talk to your Pipecat voice agent:
in healthcare, telehealth, banking, customer support, and anywhere else.

The service streams audio to the Voiceitt Speech API in real time and pushes
`InterimTranscriptionFrame` and `TranscriptionFrame` into your pipeline.

**Maintained by Voiceitt.** This integration is built and supported by the Voiceitt team.

**Tested with Pipecat v1.18.0.**

## Installation

```bash
uv add pipecat-voiceitt
```

or

```bash
pip install pipecat-voiceitt
```

Requires Python 3.11 or newer.

## Prerequisites

1. Register at [developer.voiceitt.com](https://developer.voiceitt.com/) and create an
   application to get an **App ID** and an **API key**. Voiceitt reviews new accounts before the keys work, so register before you need them.
2. Set them as environment variables:

   ```bash
   export VOICEITT_APP_ID=...
   export VOICEITT_API_KEY=...
   ```

Keep the API key on your server. Your Pipecat bot runs server-side, so this is the right place.

## Usage

```python
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)

from pipecat_voiceitt import VoiceittSTTService

stt = VoiceittSTTService(
    settings=VoiceittSTTService.Settings(
        run_itn=True,  # "one hundred twenty one" -> "121"
        run_capitalization=True,
    ),
)

context = LLMContext()
user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
    context,
    user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
)

pipeline = Pipeline(
    [
        transport.input(),
        stt,
        user_aggregator,
        llm,
        tts,
        transport.output(),
        assistant_aggregator,
    ]
)
```

## Configuration

### Constructor parameters

| Parameter | Default | Description |
|---|---|---|
| `app_id` | `VOICEITT_APP_ID` | Voiceitt App ID. |
| `api_key` | `VOICEITT_API_KEY` | Voiceitt API key. |
| `voiceitt_user_id` | `VOICEITT_USER_ID` or none | Optional ID of the end user in your app (max 36 characters). |
| `ttfs_p99_latency` | silence window + 0.75 | P99 seconds from end of speech to final transcript, used by Pipecat's turn strategies. By default it follows `streaming_vad_min_silence_length` (server default 0.75 s), also when that changes mid-call. Pass a number to fix it. |
| `session_config` | defaults | `voiceitt.SessionConfig`: timeouts, retries, audio buffer size. |
| `api_url`, `socket_url` | production | Override the Voiceitt endpoints. |
| `settings` | see below | Runtime-updatable settings. |

### Settings

All settings can change during a call with `STTUpdateSettingsFrame`. `None` keeps the Voiceitt
server default.

| Setting | Default | Description |
|---|---|---|
| `run_itn` | server default | Inverse text normalization ("one hundred twenty one" becomes "121"). |
| `run_capitalization` | server default | Capitalize the transcript. |
| `run_spoken_command_conversion` | server default | Convert spoken punctuation ("comma" becomes ","). |
| `filter_profanities` | server default | Mask profanities. |
| `streaming_vad_min_silence_length` | server default (0.75 s) | Seconds of silence after which Voiceitt closes a speech segment. |
| `save_audio` | **`False`** | Let Voiceitt store the streamed audio. Off by default. Enable it only if your users consented and your data agreement with Voiceitt allows it. |

```python
from pipecat.frames.frames import STTUpdateSettingsFrame

await worker.queue_frame(
    STTUpdateSettingsFrame(delta=VoiceittSTTService.Settings(streaming_vad_min_silence_length=1.2))
)
```

### Audio

Voiceitt takes 16 kHz mono audio. The service resamples any input rate, so 8 kHz telephony audio
(Twilio, Telnyx, Plivo) and 48 kHz WebRTC audio both work without extra setup. English only.

Voiceitt returns no confidence scores, so no confidence filtering is applied.

## Turn-taking for atypical speech

Pipecat's defaults (Silero VAD with `stop_secs=0.2` and the Smart Turn model) are tuned for
typical speech. People with atypical speech often pause mid-sentence and get cut off. In our
benchmark a pause ended the turn whenever it was longer than the wait, and each second of wait
added about a second to every reply.

Set the wait with Voiceitt's `streaming_vad_min_silence_length`, by the longest pause your users
make. The service adjusts `ttfs_p99_latency`, Pipecat's wait for the final transcript, to it.

| Preset | Pauses up to | `streaming_vad_min_silence_length` | Wait before reply (p50) |
|---|---|---|---|
| Default | short | 0.75 | 1.5 s |
| Mild | 1 s, or word by word | 1.25 | 2.0 s |
| Moderate | 2 s | 2.0 | 2.9 s |
| Severe | 3 s | 3.0 | 3.8 s |

```python
silence = 2.0  # moderate
stt = VoiceittSTTService(
    settings=VoiceittSTTService.Settings(streaming_vad_min_silence_length=silence),
)
```

Keep Smart Turn on. A longer Voiceitt window also recognizes halting speech more accurately,
because the whole phrase is one segment. Raising the VAD's `stop_secs` does not have that effect.
The window can change mid-call with `STTUpdateSettingsFrame`.

Tested on synthetic speech with inserted pauses, not yet on atypical speakers. Full guide and
numbers: [turn detection for atypical speech](https://github.com/voiceitt/voiceitt-python/blob/main/docs/turn-detection-guide.md).

## Connections, capacity, and errors

- The service connects when the pipeline starts, because Voiceitt needs a few seconds to load its
  model. Audio that arrives earlier is buffered and sent once the connection is ready.
- Each running service holds **one Voiceitt recognition slot for the whole call**, including
  silence. The slot is released when the pipeline ends.
- Voiceitt bills per second of audio streamed, including silence.
- Lost connections and server restarts are handled automatically, without losing audio.
- If Voiceitt has no free capacity, or your account reached its concurrent stream limit, the
  service retries with backoff, then pushes an `ErrorFrame` that says which limit was hit and
  marks itself unusable. Use `ProcessorUnusablePolicy.END` on your `PipelineWorker` to end the
  call cleanly, or a `ServiceSwitcher` to fall back to another STT.

```python
@stt.event_handler("on_connection_error")
async def on_connection_error(stt, message):
    logger.error(f"Voiceitt: {message}")
```

## Running the examples

### Transcription (Voiceitt only)

[`examples/bot.py`](https://github.com/voiceitt/pipecat-voiceitt/blob/main/examples/bot.py) streams your microphone to Voiceitt and prints interim and
final transcripts in the terminal: WebRTC or WebSocket transport, Silero VAD, Voiceitt STT. It needs only
your Voiceitt credentials.

```bash
cp .env.example .env    # set VOICEITT_APP_ID and VOICEITT_API_KEY
uv run --extra example examples/bot.py
```

Open http://localhost:7860/client in your browser, pick **WebRTC** or **WebSocket**, connect,
and start talking. Transcripts appear in the terminal and in the Playground's event log.

The script is the server: Pipecat's development runner starts a local web server on port 7860
that serves the Playground page and runs the pipeline for each browser connection. The browser
sends microphone audio to this local process, which streams it to Voiceitt.

### Full voice agent (optional)

Voiceitt handles speech-to-text. A voice agent that talks back also needs an LLM and a TTS
service, from any provider Pipecat supports.
[`examples/voice_agent.py`](https://github.com/voiceitt/pipecat-voiceitt/blob/main/examples/voice_agent.py) uses OpenAI for both, so it also needs your
own `OPENAI_API_KEY` (not issued by Voiceitt).

```bash
uv run --extra voice-agent examples/voice_agent.py
```

### As an integration test

The voice agent doubles as an end-to-end test with Pipecat's eval harness. It synthesizes the
user's speech locally, sends it through the running agent, and has an LLM judge the agent's
replies. It needs `OPENAI_API_KEY` for the agent and the judge.

```bash
# Terminal 1: the agent
uv run --extra eval examples/voice_agent.py

# Terminal 2: the scenario
uv run --extra eval pipecat eval run evals/voiceitt_conversation.yaml -v
```

The synthetic voice is typical speech, so this checks the integration, not accuracy on atypical
speech.

## Development

```bash
uv sync
uv run ruff check && uv run ruff format --check
uv run pytest
```

The unit tests run against a local fake of the Voiceitt API (`voiceitt.testing`); they need no
credentials.

## License

BSD 2-Clause. See [LICENSE](https://github.com/voiceitt/pipecat-voiceitt/blob/main/LICENSE).
