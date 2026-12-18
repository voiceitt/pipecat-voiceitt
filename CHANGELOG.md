# Changelog

All notable changes to this project are documented here. The project follows
[Semantic Versioning](https://semver.org/).

## [0.1.0] - Unreleased

### Added

- `VoiceittSTTService`: real-time Voiceitt speech-to-text for Pipecat, with interim and final
  transcripts. Tested with Pipecat 1.18.0.
- `VoiceittSTTService.Settings`: `run_itn`, `run_capitalization`,
  `run_spoken_command_conversion`, `filter_profanities`, `streaming_vad_min_silence_length`,
  and `save_audio`, all changeable mid-call.
- `ttfs_p99_latency` follows the silence window (`streaming_vad_min_silence_length` + 0.75 s,
  re-broadcast when the window changes mid-call) unless given.
- Any input sample rate (including 8 kHz telephony audio) is resampled to 16 kHz.
- Clear, permanent errors for capacity, concurrent-stream limits, credits, and credentials.
- `save_audio` is off unless explicitly enabled.
- Foundational example (`examples/bot.py`): real-time transcription over WebRTC or WebSocket,
  Voiceitt credentials only.
- Optional full voice agent (`examples/voice_agent.py`, LLM and TTS from OpenAI) and an eval
  scenario for `pipecat eval run`.
