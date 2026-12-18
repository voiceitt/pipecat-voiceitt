#
# Copyright (c) 2026, Voiceitt
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Voiceitt speech-to-text for Pipecat."""

from .stt import (
    VOICEITT_DEFAULT_SILENCE,
    VOICEITT_FINAL_MARGIN,
    VoiceittSTTService,
    VoiceittSTTSettings,
)
from .version import __version__

__all__ = [
    "VOICEITT_DEFAULT_SILENCE",
    "VOICEITT_FINAL_MARGIN",
    "VoiceittSTTService",
    "VoiceittSTTSettings",
    "__version__",
]
