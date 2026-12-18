#
# Copyright (c) 2026, Voiceitt
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Voiceitt speech-to-text service for Pipecat.

Voiceitt recognizes atypical speech (dysarthria, ALS, cerebral palsy, Parkinson's, stroke, and
more). This service streams the user's audio to the Voiceitt Speech API and pushes interim and
final transcripts into the pipeline.
"""

import asyncio
import os
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field, replace
from typing import Any

from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    STTMetadataFrame,
)
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import STTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from pipecat.utils.types import NOT_GIVEN, NotGiven, is_given
from voiceitt import (
    AppCredentials,
    Final,
    Interim,
    Ready,
    RecognitionOptions,
    RecognitionSession,
    Reconnecting,
    SessionConfig,
    SessionError,
    TokenProvider,
    VoiceittError,
)
from voiceitt import Event as VoiceittEvent

VOICEITT_SAMPLE_RATE = 16000
"""The only sample rate the Voiceitt API accepts. Other input rates are resampled to it."""

VOICEITT_DEFAULT_SILENCE = 0.75
"""The Voiceitt server's default ``streaming_vad_min_silence_length``, in seconds."""

VOICEITT_FINAL_MARGIN = 0.75
"""Seconds added to the silence window to get ``ttfs_p99_latency`` when it is not given.

The server sends a final after the silence window plus recognition time: 0.5 to 0.75 s at p50
on the production API (December 2026, synthetic speech). Finals are not marked ``finalized``, so
Pipecat waits this long after the user stops speaking before it ends the turn, which also gives
the user time to continue after a pause that closed a Voiceitt segment.
"""

# Settings fields sent to the server with `set_options`.
_OPTION_FIELDS = (
    "run_itn",
    "run_capitalization",
    "run_spoken_command_conversion",
    "filter_profanities",
    "streaming_vad_min_silence_length",
    "save_audio",
)


@dataclass
class VoiceittSTTSettings(STTSettings):
    """Runtime-updatable settings for :class:`VoiceittSTTService`.

    ``None`` leaves the Voiceitt server default in place. All fields can change mid-call
    with an ``STTUpdateSettingsFrame``.

    Parameters:
        run_itn: Inverse text normalization ("one hundred twenty one" becomes "121").
        run_capitalization: Capitalize the transcript.
        run_spoken_command_conversion: Convert spoken punctuation ("comma" becomes ",").
        filter_profanities: Mask profanities.
        streaming_vad_min_silence_length: Seconds of silence after which the Voiceitt server
            closes a speech segment and sends its final transcript. The server default is 0.75.
            Longer values suit speakers with long pauses, at the cost of later finals.
        save_audio: Let Voiceitt store the streamed audio. ``False`` by default. Enable it only if
            your users consented and your data agreement with Voiceitt allows it.
    """

    run_itn: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    run_capitalization: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    run_spoken_command_conversion: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    filter_profanities: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    streaming_vad_min_silence_length: float | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    save_audio: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class VoiceittSTTService(STTService):
    """Speech-to-text with Voiceitt, built for atypical speech.

    Streams audio over the Voiceitt Speech API (Socket.IO) and pushes
    ``InterimTranscriptionFrame`` and ``TranscriptionFrame``. Input at any sample rate is
    resampled to 16 kHz, so 8 kHz telephony audio works too. English only.

    The service connects when the pipeline is set up, because the server needs a few seconds to
    load its model. Audio that arrives before the connection is ready is buffered (10 s by
    default). Each service instance holds one Voiceitt recognition slot until the pipeline ends.

    The server closes a speech segment, and sends its final transcript, after
    ``streaming_vad_min_silence_length`` seconds of silence. Voiceitt has no "finalize now"
    message that keeps the text, so after the user stops speaking Pipecat's turn strategies wait
    ``ttfs_p99_latency`` for it. That wait follows the silence window unless you set it.

    Finals are not marked ``finalized``. A pause longer than the silence window closes a Voiceitt
    segment mid-sentence; ending the turn on that final cut speakers off more often in our
    benchmark (43% instead of 29% at the default window) for about 0.2 s less latency.

    Voiceitt returns no confidence scores, so no confidence filtering is applied.

    Event handlers:
        on_connected: The service connected and the server is ready to stream.
        on_disconnected: The connection was lost; the service is reconnecting.
        on_connection_error: A connection error occurred. Receives the error message.

    Example::

        stt = VoiceittSTTService(
            settings=VoiceittSTTService.Settings(streaming_vad_min_silence_length=1.0),
        )
    """

    Settings = VoiceittSTTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        app_id: str | None = None,
        api_key: str | None = None,
        voiceitt_user_id: str | None = None,
        api_url: str | None = None,
        socket_url: str | None = None,
        session_config: SessionConfig | None = None,
        ttfs_p99_latency: float | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Voiceitt STT service.

        Args:
            app_id: Voiceitt App ID. Defaults to the ``VOICEITT_APP_ID`` environment variable.
            api_key: Voiceitt API key. Defaults to the ``VOICEITT_API_KEY`` environment variable.
                Keep it on the server.
            voiceitt_user_id: Optional ID of the end user in your app (at most 36 characters),
                passed to Voiceitt at sign-in. Defaults to ``VOICEITT_USER_ID`` if set.
            api_url: Voiceitt HTTP API base URL. Defaults to production.
            socket_url: Voiceitt recognition server URL. Defaults to production.
            session_config: Connection tuning (timeouts, retries, audio buffer).
            ttfs_p99_latency: P99 seconds from end of speech to final transcript, used by
                Pipecat's turn strategies. By default the silence window plus
                ``VOICEITT_FINAL_MARGIN``, updated when the window changes mid-call.
            settings: Runtime-updatable settings. Unset fields keep their defaults.
            **kwargs: Passed to :class:`~pipecat.services.stt_service.STTService`.

        Raises:
            ValueError: If the App ID or API key is missing.
        """
        default_settings = self.Settings(
            model=None,
            language=Language.EN,
            run_itn=None,
            run_capitalization=None,
            run_spoken_command_conversion=None,
            filter_profanities=None,
            streaming_vad_min_silence_length=None,
            save_audio=False,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            ttfs_p99_latency=ttfs_p99_latency,
            settings=default_settings,
            **kwargs,
        )

        app_id = app_id or os.environ.get("VOICEITT_APP_ID")
        api_key = api_key or os.environ.get("VOICEITT_API_KEY")
        if not app_id or not api_key:
            raise ValueError(
                "Voiceitt credentials missing: pass app_id and api_key, or set "
                "VOICEITT_APP_ID and VOICEITT_API_KEY"
            )
        self._credentials = AppCredentials(
            app_id=app_id,
            api_key=api_key,
            user_id=voiceitt_user_id or os.environ.get("VOICEITT_USER_ID") or None,
        )
        self._api_url = api_url
        config = session_config or SessionConfig()
        self._session_config = replace(config, socket_url=socket_url) if socket_url else config

        self._tokens: TokenProvider | None = None
        self._session: RecognitionSession | None = None
        self._connect_task: asyncio.Task | None = None
        self._events_task: asyncio.Task | None = None
        self._fixed_ttfs = ttfs_p99_latency

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as this service supports metrics.
        """
        return True

    def service_metadata_frame(self) -> STTMetadataFrame:
        """Build the metadata frame that tells Pipecat's turn strategies how long finals take.

        Returns:
            An ``STTMetadataFrame`` with ``ttfs_p99_latency``: the value given to the
            constructor, or the current silence window plus ``VOICEITT_FINAL_MARGIN``.
        """
        return STTMetadataFrame(service_name=self.name, ttfs_p99_latency=self._final_wait())

    def _final_wait(self) -> float:
        if self._fixed_ttfs is not None:
            return self._fixed_ttfs
        silence = self._settings.streaming_vad_min_silence_length
        if not is_given(silence) or silence is None:
            silence = VOICEITT_DEFAULT_SILENCE
        return silence + VOICEITT_FINAL_MARGIN

    @property
    def send_sample_rate(self) -> int:
        """Sample rate audio is sent at. Voiceitt accepts 16 kHz only.

        Returns:
            16000.
        """
        return VOICEITT_SAMPLE_RATE

    def language_to_service_language(self, language: Language) -> str | None:
        """Map a Pipecat language to Voiceitt's. Voiceitt supports English only.

        Args:
            language: The requested language.

        Returns:
            ``"en"`` for English variants, otherwise ``None``.
        """
        if str(language.value).lower().startswith("en"):
            return "en"
        logger.warning(f"{self}: Voiceitt supports English only, ignoring language {language}")
        return None

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and start connecting to Voiceitt.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        await self._connect()

    async def stop(self, frame: EndFrame):
        """Stop the service on a graceful end.

        Args:
            frame: The end frame.
        """
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Stop the service immediately.

        Args:
            frame: The cancel frame.
        """
        await super().cancel(frame)
        await self._disconnect()

    async def cleanup(self):
        """Release the Voiceitt connection and its recognition slot."""
        await super().cleanup()
        await self._disconnect()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Send 16 kHz audio to Voiceitt. Results arrive asynchronously.

        Args:
            audio: 16-bit mono PCM at 16 kHz.

        Yields:
            None. Transcripts are pushed when the server sends them.
        """
        if self._session is not None:
            await self._session.send_audio(audio)
        yield None

    async def _update_settings(self, delta: STTSettings) -> dict[str, Any]:
        """Apply a settings delta. Recognition options are changed on the live connection."""
        changed = await super()._update_settings(delta)
        if not changed:
            return changed

        options = {name: getattr(self._settings, name) for name in _OPTION_FIELDS}
        if changed.keys() & set(_OPTION_FIELDS) and self._session is not None:
            await self._session.update_options(**options)
        if "streaming_vad_min_silence_length" in changed and self._fixed_ttfs is None:
            # The turn strategies read the final-transcript wait from this frame.
            await self.broadcast_service_metadata()

        unhandled = changed.keys() - set(_OPTION_FIELDS)
        if unhandled:
            self._warn_unhandled_updated_settings(unhandled)
        return changed

    def _recognition_options(self) -> RecognitionOptions:
        values = {name: getattr(self._settings, name) for name in _OPTION_FIELDS}
        values = {name: value for name, value in values.items() if is_given(value)}
        return RecognitionOptions(**values)

    async def _connect(self):
        if self._session is not None:
            return
        self._tokens = TokenProvider(self._credentials, api_url=self._api_url)
        self._session = RecognitionSession(
            token_provider=self._tokens,
            options=self._recognition_options(),
            config=self._session_config,
        )
        self._events_task = self.create_task(self._receive_events(), f"{self}::events")
        self._connect_task = self.create_task(self._start_session(), f"{self}::connect")

    async def _disconnect(self):
        """Close the session and release everything. Safe to call more than once."""
        if self._connect_task is not None:
            await self.cancel_task(self._connect_task)
            self._connect_task = None
        session, self._session = self._session, None
        if session is not None:
            await session.aclose()
        if self._events_task is not None:
            await self.cancel_task(self._events_task)
            self._events_task = None
        tokens, self._tokens = self._tokens, None
        if tokens is not None:
            await tokens.aclose()

    async def _start_session(self):
        session = self._session
        if session is None:
            return
        logger.debug(f"{self}: connecting to Voiceitt")
        try:
            await session.start()
        except VoiceittError as error:
            await self._report_error(error, fatal=True)

    async def _receive_events(self):
        session = self._session
        if session is None:
            return
        async for event in session.events():
            await self._handle_event(event)

    async def _handle_event(self, event: VoiceittEvent):
        if isinstance(event, Interim):
            await self.push_frame(
                InterimTranscriptionFrame(
                    event.text,
                    self._user_id,
                    time_now_iso8601(),
                    Language.EN,
                    result=event,
                )
            )
        elif isinstance(event, Final):
            # Report usage before the transcription so tracing attaches it to the STT span.
            await self.emit_stt_usage_metrics()
            await self._push_transcription_runs(
                [(None, event.text)], language=Language.EN, result=event
            )
            await self._handle_transcription(event.text, True, Language.EN)
        elif isinstance(event, Ready):
            logger.debug(f"{self}: Voiceitt ready in {event.connect_seconds:.2f}s")
            await self._call_event_handler("on_connected")
        elif isinstance(event, Reconnecting):
            logger.warning(f"{self}: Voiceitt connection lost, reconnecting: {event.error}")
            await self._call_event_handler("on_disconnected")
        elif isinstance(event, SessionError):
            await self._report_error(event.error, fatal=event.fatal)

    async def _report_error(self, error: VoiceittError, *, fatal: bool):
        hint = error.hint
        message = f"Voiceitt {error.reason.value}: {error.message}"
        if hint:
            message = f"{message}. {hint}"
        await self._call_event_handler("on_connection_error", message)
        await self.push_error(message, exception=error, force_treat_as_permanent=fatal)

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Language | None = None
    ):
        """Handle a transcription result with tracing."""
        pass
