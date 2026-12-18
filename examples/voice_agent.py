#
# Copyright (c) 2026, Voiceitt
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Full voice agent with Voiceitt speech-to-text (optional example).

Voiceitt does the speech-to-text. A voice agent also needs an LLM to write replies and a TTS
to speak them; this example uses OpenAI for both, with your own OpenAI key. Any other Pipecat
LLM and TTS service works the same way. For Voiceitt alone, see ``bot.py``.

Pipeline: transport, Silero VAD and Smart Turn (in the user aggregator), Voiceitt STT,
OpenAI LLM, OpenAI TTS.

Required environment variables (see .env.example):

- VOICEITT_APP_ID, VOICEITT_API_KEY: from https://developer.voiceitt.com/
- OPENAI_API_KEY: your own OpenAI key, for the LLM and TTS (not issued by Voiceitt)

Run it::

    cp .env.example .env
    uv run --extra voice-agent examples/voice_agent.py

Then open http://localhost:7860/client in your browser and start talking.

This file is also the integration test: with it running, ``pipecat eval run`` connects to
ws://localhost:7860/ws and plays the scenario in ``evals/`` (see the README).
"""

import os

from dotenv import load_dotenv
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.evals.transport import EvalTransportParams
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.serializers.protobuf import ProtobufFrameSerializer
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.tts import OpenAITTSService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.workers.runner import WorkerRunner

from pipecat_voiceitt import VoiceittSTTService

load_dotenv(override=True)

transport_params = {
    "eval": lambda: EvalTransportParams(audio_in_enabled=True, audio_out_enabled=True),
    "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    # Plain WebSocket clients need a serializer; the Playground uses Protobuf.
    "websocket": lambda: FastAPIWebsocketParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        serializer=ProtobufFrameSerializer(),
    ),
}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting bot")

    # Reads VOICEITT_APP_ID and VOICEITT_API_KEY. Audio storage stays off (save_audio=False).
    stt = VoiceittSTTService(
        settings=VoiceittSTTService.Settings(
            run_itn=True,
            run_capitalization=True,
        ),
    )

    llm = OpenAILLMService(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=OpenAILLMService.Settings(
            system_instruction=(
                "You are a patient, friendly assistant in a voice conversation. The user may "
                "speak slowly, pause often, or be hard to understand. Never finish their "
                "sentences for them. If a transcript looks incomplete or unclear, ask a short "
                "clarifying question. Your replies are spoken aloud, so avoid emojis, lists, "
                "and formatting. Keep replies brief."
            ),
        ),
    )

    tts = OpenAITTSService(api_key=os.environ["OPENAI_API_KEY"])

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

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        # End the call cleanly if Voiceitt cannot be reached (for example, no capacity).
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @stt.event_handler("on_connection_error")
    async def on_connection_error(stt, message):
        logger.error(f"Voiceitt: {message}")

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        context.add_message(
            {"role": "developer", "content": "Please introduce yourself to the user."}
        )
        await worker.queue_frames([LLMRunFrame()])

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
