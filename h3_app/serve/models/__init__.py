"""Unified model runners for `h3-serve` (`h3_app.serve.models`)."""

from __future__ import annotations

from .amphion_live import AmphionLiveConfig, AmphionLiveRunner
from .cohere_transcribe import CohereTranscribeRunner
from .drama3 import Drama3EngineConfig, Drama3ModelRunner
from .fish_realtime import (
    FishAtdSession,
    FishAtdTurnDetector,
    FishCausalAudioEncoder,
    FishLogMelFrontend,
    FishRealtimeRunner,
)
from .geometry import DepthPro2Runner, MoGe3Runner
from .haru import HaruDuplexRunner, HaruFrameEmission, HaruMeanFlowHead
from .hymt2 import HyMT2Config, HyMT2ModelRunner
from .kandinsky3d import Kandinsky3DGeometryRunner, Kandinsky3DTextureRunner
from .kandinsky_imagesr import KandinskyImageSRRunner
from .minicpm_o import (
    DuplexTokenTable,
    MiniCPMDuplexSession,
    MiniCPMOmniRunner,
    MiniCPMTTSDecoder,
    MiniCPMWhisperAudioTower,
)
from .moss import MossEngineConfig, MossModelRunner
from .nemotron_diar import NemotronDiarizationRunner
from .nemotron_transcribe import NemotronTranscribeConfig, NemotronTranscribeRunner
from .qwen_aligner import QwenForcedAlignTextProcessor, QwenForcedAlignerConfig, QwenForcedAlignerRunner
from .qwen_asr import QwenASRConfig, QwenASRModelRunner
from .qwen_voice import QwenVoiceConfig, QwenVoiceDesignRunner
from .s2pro import S2ProEngineConfig, S2ProModelRunner
from .sam31 import SAM31DetectModel, SAM31Query, SAM31Runner
from .sr_corrnet import SRCorrNetRunner
from .stable_audio3 import StableAudio3Runner, T5GemmaTextEncoder
from .unlimited_svg import UnlimitedSVGConfig, UnlimitedSVGRunner
from .voice_isolator import VoiceIsolatorRunner
from .wespeaker import WeSpeakerRunner
from .zonos3 import RegisteredVoice, Zonos3SmallRunner, Zonos3Tokenizer

__all__ = [
    "AmphionLiveConfig",
    "AmphionLiveRunner",
    "CohereTranscribeRunner",
    "DepthPro2Runner",
    "Drama3EngineConfig",
    "Drama3ModelRunner",
    "DuplexTokenTable",
    "FishAtdSession",
    "FishAtdTurnDetector",
    "FishCausalAudioEncoder",
    "FishLogMelFrontend",
    "FishRealtimeRunner",
    "HaruDuplexRunner",
    "HaruFrameEmission",
    "HaruMeanFlowHead",
    "HyMT2Config",
    "HyMT2ModelRunner",
    "Kandinsky3DGeometryRunner",
    "Kandinsky3DTextureRunner",
    "KandinskyImageSRRunner",
    "MiniCPMDuplexSession",
    "MiniCPMOmniRunner",
    "MiniCPMTTSDecoder",
    "MiniCPMWhisperAudioTower",
    "MoGe3Runner",
    "MossEngineConfig",
    "MossModelRunner",
    "NemotronDiarizationRunner",
    "NemotronTranscribeConfig",
    "NemotronTranscribeRunner",
    "QwenASRConfig",
    "QwenASRModelRunner",
    "QwenForcedAlignTextProcessor",
    "QwenForcedAlignerConfig",
    "QwenForcedAlignerRunner",
    "QwenVoiceConfig",
    "QwenVoiceDesignRunner",
    "RegisteredVoice",
    "S2ProEngineConfig",
    "S2ProModelRunner",
    "SAM31DetectModel",
    "SAM31Query",
    "SAM31Runner",
    "SRCorrNetRunner",
    "StableAudio3Runner",
    "T5GemmaTextEncoder",
    "UnlimitedSVGConfig",
    "UnlimitedSVGRunner",
    "VoiceIsolatorRunner",
    "WeSpeakerRunner",
    "Zonos3SmallRunner",
    "Zonos3Tokenizer",
]
