#
# Copyright (c) 2026, Voiceitt
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Tests for VoiceittSTTService, driven through a Pipecat pipeline against a fake Voiceitt API."""

from collections.abc import AsyncIterator

import pytest
from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    STTMetadataFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from voiceitt import ReconnectPolicy, SessionConfig
from voiceitt.testing import FakeVoiceittServer, ScriptStep

from pipecat_voiceitt import VOICEITT_FINAL_MARGIN, VoiceittSTTService

FAST = ReconnectPolicy(base_delay=0.01, max_delay=0.02, max_attempts=2)


@pytest.fixture
async def server() -> AsyncIterator[FakeVoiceittServer]:
    async with FakeVoiceittServer() as fake:
        yield fake


def make_stt(server: FakeVoiceittServer, **kwargs) -> VoiceittSTTService:
    return VoiceittSTTService(
        app_id=server.app_id,
        api_key=server.api_key,
        api_url=server.api_url,
        socket_url=server.socket_url,
        session_config=SessionConfig(
            connect_timeout=2.0, ready_timeout=2.0, connect_policy=FAST, reconnect_policy=FAST
        ),
        **kwargs,
    )


def audio(seconds: float, sample_rate: int = 16000) -> InputAudioRawFrame:
    return InputAudioRawFrame(
        audio=b"\x00\x00" * int(sample_rate * seconds), sample_rate=sample_rate, num_channels=1
    )


async def test_connects_at_setup_with_audio_storage_off(server: FakeVoiceittServer):
    stt = make_stt(server)
    await run_test(stt, frames_to_send=[SleepFrame(sleep=0.3)], start_timeout=5.0)

    client = server.last
    assert client.options[0]["save_audio"] is False
    assert client.options[0]["recognition_mode"] == "dictation"
    # Teardown releases the recognition slot.
    assert "disconnect_request" in client.received


@pytest.mark.parametrize("sample_rate", [8000, 16000, 48000])
async def test_any_input_rate_is_sent_as_16khz(server: FakeVoiceittServer, sample_rate: int):
    stt = make_stt(server)
    await run_test(
        stt,
        frames_to_send=[SleepFrame(sleep=0.2), audio(0.4, sample_rate), SleepFrame(sleep=0.3)],
        start_timeout=5.0,
    )

    client = server.last
    assert set(client.audio_types) == {"int16"}
    # The resampler may hold back a few milliseconds.
    assert client.audio_seconds == pytest.approx(0.4, abs=0.03)


async def test_interim_and_final_transcripts(server: FakeVoiceittServer):
    server.script = (
        ScriptStep(0.2, "start_of_speech", {"segment_id": 0}),
        ScriptStep(
            0.2,
            "partial_recognition",
            {"text": "HELLO", "unstable_text": "WORLD", "segment_id": 0},
        ),
        ScriptStep(0.4, "recognition", {"text": "Hello world.", "segment_id": 0}),
    )
    stt = make_stt(server)
    down, _ = await run_test(
        stt,
        frames_to_send=[SleepFrame(sleep=0.2), audio(0.2), audio(0.2), SleepFrame(sleep=0.3)],
        start_timeout=5.0,
    )

    interims = [f for f in down if isinstance(f, InterimTranscriptionFrame)]
    finals = [f for f in down if isinstance(f, TranscriptionFrame)]
    assert [f.text for f in interims] == ["HELLO WORLD"]
    assert [f.text for f in finals] == ["Hello world."]
    assert finals[0].language == Language.EN
    # Not finalized: a Voiceitt segment can close at a pause mid-sentence.
    assert not finals[0].finalized


@pytest.mark.parametrize(
    ("settings", "ttfs", "expected"),
    [
        (None, None, 0.75 + VOICEITT_FINAL_MARGIN),
        (VoiceittSTTService.Settings(streaming_vad_min_silence_length=2.0), None, 2.75),
        (VoiceittSTTService.Settings(streaming_vad_min_silence_length=2.0), 1.5, 1.5),
    ],
)
async def test_final_wait_follows_the_silence_window(
    server: FakeVoiceittServer,
    settings: VoiceittSTTService.Settings | None,
    ttfs: float | None,
    expected: float,
):
    stt = make_stt(server, settings=settings, ttfs_p99_latency=ttfs)
    down, _ = await run_test(stt, frames_to_send=[SleepFrame(sleep=0.2)], start_timeout=5.0)

    waits = [f.ttfs_p99_latency for f in down if isinstance(f, STTMetadataFrame)]
    assert waits == [pytest.approx(expected)]


async def test_final_wait_is_rebroadcast_when_the_window_changes(server: FakeVoiceittServer):
    stt = make_stt(server)
    down, _ = await run_test(
        stt,
        frames_to_send=[
            SleepFrame(sleep=0.2),
            STTUpdateSettingsFrame(
                delta=VoiceittSTTService.Settings(streaming_vad_min_silence_length=3.0)
            ),
            SleepFrame(sleep=0.2),
        ],
        start_timeout=5.0,
    )

    waits = [f.ttfs_p99_latency for f in down if isinstance(f, STTMetadataFrame)]
    assert waits == [pytest.approx(1.5), pytest.approx(3.75)]


async def test_vad_stop_does_not_end_the_server_stream(server: FakeVoiceittServer):
    # `stop_stream_processing` drops the open segment's text, so the local VAD must not send it.
    # The final comes from the server's own silence detection.
    server.script = (
        ScriptStep(0.2, "start_of_speech", {"segment_id": 0}),
        ScriptStep(0.6, "recognition", {"text": "Turn it off.", "segment_id": 0}),
    )
    stt = make_stt(server)
    down, _ = await run_test(
        stt,
        frames_to_send=[
            SleepFrame(sleep=0.2),
            VADUserStartedSpeakingFrame(),
            audio(0.4),
            VADUserStoppedSpeakingFrame(stop_secs=0.2),
            audio(0.2),
            SleepFrame(sleep=0.3),
        ],
        start_timeout=5.0,
    )

    assert "stop_stream_processing" not in server.last.received
    finals = [f for f in down if isinstance(f, TranscriptionFrame)]
    assert [f.text for f in finals] == ["Turn it off."]


async def test_settings_are_applied_at_connect_and_mid_call(server: FakeVoiceittServer):
    stt = make_stt(
        server,
        settings=VoiceittSTTService.Settings(run_itn=True, streaming_vad_min_silence_length=1.2),
    )
    await run_test(
        stt,
        frames_to_send=[
            SleepFrame(sleep=0.3),
            STTUpdateSettingsFrame(
                delta=VoiceittSTTService.Settings(streaming_vad_min_silence_length=1.5)
            ),
            SleepFrame(sleep=0.2),
        ],
        start_timeout=5.0,
    )

    first, second = server.last.options[:2]
    assert first["run_itn"] is True
    assert first["streaming_vad_min_silence_length"] == 1.2
    assert second["streaming_vad_min_silence_length"] == 1.5
    assert second["run_itn"] is True
    assert second["save_audio"] is False


async def test_capacity_error_is_reported_as_permanent(server: FakeVoiceittServer):
    server.refuse_connections.extend(["Capacity exceeded"] * 10)
    stt = make_stt(server)
    errors: list[str] = []

    @stt.event_handler("on_connection_error")
    async def on_connection_error(_stt, message):
        errors.append(message)

    _, up = await run_test(stt, frames_to_send=[SleepFrame(sleep=0.5)], start_timeout=5.0)

    error_frames = [f for f in up if isinstance(f, ErrorFrame)]
    assert error_frames
    assert "capacity" in error_frames[-1].error.lower()
    assert not stt.is_usable
    assert errors and "no free recognition capacity" in errors[-1]


async def test_missing_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("VOICEITT_APP_ID", raising=False)
    monkeypatch.delenv("VOICEITT_API_KEY", raising=False)
    with pytest.raises(ValueError, match="VOICEITT_APP_ID"):
        VoiceittSTTService()


async def test_credentials_from_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VOICEITT_APP_ID", "app")
    monkeypatch.setenv("VOICEITT_API_KEY", "secret-value")
    stt = VoiceittSTTService()
    assert "secret-value" not in repr(stt._credentials)


async def test_non_english_language_is_ignored(server: FakeVoiceittServer):
    stt = make_stt(server, settings=VoiceittSTTService.Settings(language=Language.DE))
    assert stt._settings.language == Language.DE
    assert stt.language_to_service_language(Language.EN_GB) == "en"
