#
# Copyright (c) 2026, Voiceitt
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Real-time transcription with Voiceitt speech-to-text.

Speak into your microphone and watch interim and final transcripts in the terminal. Only
Voiceitt credentials are needed.

Pipeline: transport, Silero VAD, Voiceitt STT, a transcript logger.

Voiceitt detects the end of each phrase itself and sends the final transcript after a short
silence. The VAD is not needed for transcription; it is here because a voice agent uses it to
detect the user's turns and interruptions.

Required environment variables (see .env.example):

- VOICEITT_APP_ID, VOICEITT_API_KEY: from https://developer.voiceitt.com/

Run it::

    cp .env.example .env
    uv run --extra example examples/bot.py

Then open http://localhost:7860/client in your browser, pick WebRTC or WebSocket, connect, and
start talking.

For a full voice agent that also replies (LLM and TTS), see ``voice_agent.py``.
"""

from dotenv import load_dotenv
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import Frame, InterimTranscriptionFrame, TranscriptionFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.serializers.protobuf import ProtobufFrameSerializer
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.workers.runner import WorkerRunner

from pipecat_voiceitt import VoiceittSTTService

load_dotenv(override=True)


class TranscriptionLogger(FrameProcessor):
    """Prints Voiceitt transcripts and passes every frame through."""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Print interim and final transcripts."""
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            print(f"Final:   {frame.text}")
        elif isinstance(frame, InterimTranscriptionFrame):
            print(f"Interim: {frame.text}")

        await self.push_frame(frame, direction)


# Both work from the Playground at http://localhost:7860/client.
transport_params = {
    "webrtc": lambda: TransportParams(audio_in_enabled=True),
    # Plain WebSocket clients need a serializer; the Playground uses Protobuf.
    "websocket": lambda: FastAPIWebsocketParams(
        audio_in_enabled=True,
        serializer=ProtobufFrameSerializer(),
    ),
}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting transcription bot")

    # Reads VOICEITT_APP_ID and VOICEITT_API_KEY. Audio storage stays off (save_audio=False).
    stt = VoiceittSTTService(
        settings=VoiceittSTTService.Settings(
            run_itn=True,
            run_capitalization=True,
        ),
    )

    vad = VADProcessor(vad_analyzer=SileroVADAnalyzer())

    pipeline = Pipeline([transport.input(), vad, stt, TranscriptionLogger(), transport.output()])

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        # End cleanly if Voiceitt cannot be reached (for example, no capacity).
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @stt.event_handler("on_connection_error")
    async def on_connection_error(stt, message):
        logger.error(f"Voiceitt: {message}")

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
