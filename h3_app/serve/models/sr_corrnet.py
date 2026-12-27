"""Unified `h3-serve` runner for SR-CorrNet overlapping speech separation (`h3_app.serve.models.sr_corrnet`).

Keeps `SR_CorrNet_SS` (`shinuh/sr-corrnet-ss-1ch-wsj-*`, 2–5 overlapping speakers) resident in the
shared `h3-serve` CUDA context with:
- Exact RMS normalization / restoration matching `tools_worker._separate_overlap_window`.
- `<0.1s` pinned-RAM `/sleep` & `/wake_up` via `_offload_module_to_pinned_cpu` / `_restore_module_to_device`.
- Serves `POST /v1/audio/separate` returning per-speaker PCM16 WAV stems (`stems_wav_base64`).
"""

from __future__ import annotations

import base64
from pathlib import Path
import threading
from typing import Any, Callable

import numpy as np
import torch

from h3_app.serve.codecs.modded_dac import decode_audio_bytes_mono, encode_pcm16_wav
from h3_app.serve.models._common import (
    offload_module_to_pinned_cpu as _offload_module_to_pinned_cpu,
    restore_module_to_device as _restore_module_to_device,
)

DEFAULT_SR_CORRNET_MODEL_ID = "shinuh/sr-corrnet-ss-1ch-wsj-fix-2spk"
DEFAULT_SAMPLE_RATE = 16000


class SRCorrNetRunner:
    """Resident `h3-serve` runner for SR-CorrNet overlapping speech separation."""

    model_id: str = DEFAULT_SR_CORRNET_MODEL_ID

    def __init__(
        self,
        ss_inference: Any,
        *,
        model_id: str = DEFAULT_SR_CORRNET_MODEL_ID,
        device: torch.device | str = "cuda:0",
        sample_rate: int | None = None,
    ) -> None:
        self._ss = ss_inference
        self.model_id = model_id
        self.device = torch.device(device)
        engine = getattr(ss_inference, "engine", None)
        self.sample_rate = int(sample_rate or getattr(engine, "fs", DEFAULT_SAMPLE_RATE) or DEFAULT_SAMPLE_RATE)

        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._sleeping = False
        self._active_requests = 0
        self._processed_windows = 0

    def _torch_module(self) -> torch.nn.Module | None:
        engine = getattr(self._ss, "engine", None)
        for attr in ("model", "nnet", "net"):
            mod = getattr(engine, attr, None) if engine is not None else getattr(self._ss, attr, None)
            if isinstance(mod, torch.nn.Module):
                return mod
        if isinstance(self._ss, torch.nn.Module):
            return self._ss
        return None

    @property
    def is_sleeping(self) -> bool:
        with self._state_lock:
            return self._sleeping

    @property
    def active_requests(self) -> int:
        with self._state_lock:
            return self._active_requests

    def footprint_mib(self) -> float:
        return 0.6 * 1024.0

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "active_requests": int(self._active_requests),
                "processed_windows": int(self._processed_windows),
                "sample_rate": self.sample_rate,
            }

    def sleep(self) -> None:
        with self._lock:
            with self._state_lock:
                if self._sleeping:
                    return
                if self._active_requests > 0:
                    raise RuntimeError("Cannot sleep SRCorrNetRunner while requests are active")
            mod = self._torch_module()
            if mod is not None:
                _offload_module_to_pinned_cpu(mod, self.device)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            with self._state_lock:
                self._sleeping = True

    def wake_up(self) -> None:
        with self._lock:
            with self._state_lock:
                if not self._sleeping:
                    return
            mod = self._torch_module()
            if mod is not None:
                _restore_module_to_device(mod, self.device)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            with self._state_lock:
                self._sleeping = False

    def stop(self) -> None:
        with self._lock:
            self._ss = None
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    @classmethod
    def load(
        cls,
        model_path: str | Path,
        *,
        model_id: str = DEFAULT_SR_CORRNET_MODEL_ID,
        device: torch.device | str = "cuda:0",
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "SRCorrNetRunner":
        import yaml
        from sr_corrnet import SSInference

        dev = torch.device(device)
        src = Path(model_path).resolve()
        if src.is_dir():
            cfg_path = src / "config.yaml"
            ckpt_path = src / "model.pt"
            if not ckpt_path.is_file():
                cands = sorted(src.glob("*.pt")) + sorted(src.glob("*.pth"))
                if not cands:
                    raise FileNotFoundError(f"No SR-CorrNet .pt checkpoint found in {src}")
                ckpt_path = cands[0]
        else:
            ckpt_path = src
            cfg_path = src.parent / "config.yaml"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing SR-CorrNet config.yaml beside {ckpt_path}")

        stamp(f"Loading SR-CorrNet ({model_id}) onto {dev}")
        config = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        ss = SSInference.from_pretrained(config=config, checkpoint_path=str(ckpt_path), device=str(dev))
        return cls(ss, model_id=model_id, device=dev)

    @torch.inference_mode()
    def separate_waveform(self, samples: np.ndarray, *, speaker_count: int = 2) -> list[np.ndarray]:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size < self.sample_rate // 4 or not np.isfinite(arr).all():
            return []
        scale = float(arr.std())
        if scale < 1e-4:
            return []

        normed = (arr / scale).astype(np.float32)
        wav_t = torch.from_numpy(normed).unsqueeze(0).to(self.device)
        n_spks_t = torch.tensor(max(2, int(speaker_count)), dtype=torch.long, device=self.device)

        with self._lock:
            if self._sleeping:
                raise RuntimeError("SRCorrNetRunner is sleeping; wake_up() before inference")
            res = self._ss.process_waveform(wav_t, n_spks=n_spks_t)

        raw_stems = res.get("waveforms") if isinstance(res, dict) else res
        stems: list[np.ndarray] = []
        for stem in raw_stems or ():
            s_np = stem.detach().float().cpu().numpy().reshape(-1) if torch.is_tensor(stem) else np.asarray(stem, dtype=np.float32).reshape(-1)
            if s_np.size > arr.size:
                s_np = s_np[: arr.size]
            elif s_np.size < arr.size:
                s_np = np.pad(s_np, (0, arr.size - s_np.size))
            s_np = np.clip(s_np * scale, -1.0, 1.0).astype(np.float32)
            stems.append(s_np)
        return stems

    def separate_http(
        self,
        *,
        audio_sources: list[Path | bytes],
        speaker_count: int = 2,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        with self._state_lock:
            self._active_requests += 1
        try:
            outputs: list[dict[str, Any]] = []
            for src in audio_sources:
                if cancel_event is not None and cancel_event.is_set():
                    break
                raw = src.read_bytes() if isinstance(src, Path) else src
                wav_np = decode_audio_bytes_mono(raw, target_sr=self.sample_rate)
                stems = self.separate_waveform(wav_np, speaker_count=speaker_count)
                stems_b64 = [
                    base64.b64encode(encode_pcm16_wav(s, self.sample_rate)).decode("ascii")
                    for s in stems
                ]
                outputs.append({"stems_wav_base64": stems_b64, "sample_rate": self.sample_rate})
            with self._state_lock:
                self._processed_windows += len(outputs)
            if len(outputs) == 1:
                return {**outputs[0], "clips": outputs}
            return {"clips": outputs}
        finally:
            with self._state_lock:
                self._active_requests = max(0, self._active_requests - 1)


__all__ = [
    "DEFAULT_SR_CORRNET_MODEL_ID",
    "SRCorrNetRunner",
]
