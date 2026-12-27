"""Zero-`pyannote` WeSpeaker ResNet34-LM speaker embedding runner (`h3_app.serve.models.wespeaker`).

Implements `pyannote/wespeaker-voxceleb-resnet34-LM` natively on PyTorch:
- Kaldi-compatible 80-bin 16 kHz Hamming log-mel filterbank (with global mean centering).
- Exact `ResNet34` (`m_channels=32`, `feat_dim=80`, `embed_dim=256`, `TSTP` mean+std temporal
  statistics pooling) matching upstream `resnet.*` checkpoint keys (`.pt`, `.ckpt`, or `.safetensors`).
- Returns L2-normalized 256-dim speaker embeddings for single or batched audio clips plus optional
  pairwise cosine similarity matrix.
- `<0.1s` pinned-RAM `/sleep` & `/wake_up`.
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from h3_app.dubbing.moss_engine import build_slaney_mel_filters, decode_audio_to_mono_16k
from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.models._common import (
    offload_module_to_pinned_cpu as _offload_module_to_pinned_cpu,
    restore_module_to_device as _restore_module_to_device,
)

DEFAULT_WESPEAKER_MODEL_ID = "pyannote/wespeaker-voxceleb-resnet34-LM"
SAMPLE_RATE = 16000


# ---------------------------------------------------------------------------
# Pure-PyTorch WeSpeaker ResNet34 (Exact Upstream Key Layout)
# ---------------------------------------------------------------------------


class _TSTP(nn.Module):
    """Temporal statistics pooling: concatenates temporal mean and std."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.in_dim = in_dim

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # [B, C, F, T] -> [B, C*F, T]
        b, c, f_dim, t = features.shape
        flat = features.reshape(b, c * f_dim, t)
        mean = flat.mean(dim=-1)
        std = torch.sqrt(flat.var(dim=-1, unbiased=False) + 1e-7)
        return torch.cat((mean, std), dim=1)


class _BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut: nn.Module = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class WeSpeakerResNet34(nn.Module):
    """Exact WeSpeaker ResNet34 speaker embedding backbone (`embed_dim=256`)."""

    def __init__(
        self,
        *,
        m_channels: int = 32,
        feat_dim: int = 80,
        embed_dim: int = 256,
        num_blocks: tuple[int, int, int, int] = (3, 4, 6, 3),
        two_emb_layer: bool = False,
    ) -> None:
        super().__init__()
        self.in_planes = m_channels
        self.feat_dim = feat_dim
        self.embed_dim = embed_dim
        self.stats_dim = (feat_dim // 8) * m_channels * 8
        self.two_emb_layer = two_emb_layer

        self.conv1 = nn.Conv2d(1, m_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(m_channels)
        self.layer1 = self._make_layer(m_channels, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(m_channels * 2, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(m_channels * 4, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(m_channels * 8, num_blocks[3], stride=2)
        self.pool = _TSTP(in_dim=self.stats_dim)
        self.seg_1 = nn.Linear(self.stats_dim * 2, embed_dim)
        if two_emb_layer:
            self.seg_bn_1: nn.Module = nn.BatchNorm1d(embed_dim, affine=False)
            self.seg_2: nn.Module = nn.Linear(embed_dim, embed_dim)
        else:
            self.seg_bn_1 = nn.Identity()
            self.seg_2 = nn.Identity()

    def _make_layer(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (blocks - 1)
        layers = []
        for s in strides:
            layers.append(_BasicBlock(self.in_planes, planes, stride=s))
            self.in_planes = planes * _BasicBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, fbank: torch.Tensor) -> torch.Tensor:
        # fbank: [B, T, F] -> [B, 1, F, T]
        x = fbank.transpose(1, 2).unsqueeze(1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        pooled = self.pool(x)
        emb = self.seg_1(pooled)
        if self.two_emb_layer:
            emb = self.seg_2(F.relu(self.seg_bn_1(emb)))
        return emb


# ---------------------------------------------------------------------------
# Native Runner (`ManagedModelRunner`)
# ---------------------------------------------------------------------------


class WeSpeakerRunner:
    """Resident `h3-serve` runner for WeSpeaker ResNet34-LM speaker embeddings."""

    model_id: str = DEFAULT_WESPEAKER_MODEL_ID

    def __init__(
        self,
        model: WeSpeakerResNet34,
        *,
        model_id: str = DEFAULT_WESPEAKER_MODEL_ID,
        device: torch.device | str = "cuda:0",
        num_mel_bins: int = 80,
    ) -> None:
        self.model = model
        self.model_id = model_id
        self.device = torch.device(device)
        self.num_mel_bins = int(num_mel_bins)
        self.n_fft = 512
        self.win_length = 400
        self.hop_length = 160

        self._mel_filters: torch.Tensor | None = None
        self._hamming_window: torch.Tensor | None = None
        self._init_fe_buffers(self.device)

        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._sleeping = False
        self._active_requests = 0
        self._embedded_clips = 0

    def _init_fe_buffers(self, device: torch.device) -> None:
        mel_np = build_slaney_mel_filters(
            num_frequency_bins=self.n_fft // 2 + 1,
            num_mel_filters=self.num_mel_bins,
            min_frequency=20.0,
            max_frequency=float(SAMPLE_RATE // 2),
            sampling_rate=SAMPLE_RATE,
        )
        self._mel_filters = torch.from_numpy(mel_np.T.copy()).to(device=device, dtype=torch.float32)
        self._hamming_window = torch.hamming_window(self.win_length, periodic=False, dtype=torch.float32, device=device)

    @property
    def is_sleeping(self) -> bool:
        with self._state_lock:
            return self._sleeping

    @property
    def active_requests(self) -> int:
        with self._state_lock:
            return self._active_requests

    def footprint_mib(self) -> float:
        return 0.25 * 1024.0  # ~26 MB weights + working room

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "active_requests": int(self._active_requests),
                "embedded_clips": int(self._embedded_clips),
                "embed_dim": int(self.model.embed_dim),
            }

    def sleep(self) -> None:
        with self._lock:
            with self._state_lock:
                if self._sleeping:
                    return
                if self._active_requests > 0:
                    raise RuntimeError("Cannot sleep WeSpeakerRunner while requests are active")
            self._mel_filters = None
            self._hamming_window = None
            _offload_module_to_pinned_cpu(self.model, self.device)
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
            _restore_module_to_device(self.model, self.device)
            self._init_fe_buffers(self.device)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            with self._state_lock:
                self._sleeping = False

    def stop(self) -> None:
        with self._lock:
            self._mel_filters = None
            self._hamming_window = None
            self.model = None  # type: ignore[assignment]
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    @classmethod
    def load(
        cls,
        model_path: str | Path,
        *,
        model_id: str = DEFAULT_WESPEAKER_MODEL_ID,
        device: torch.device | str = "cuda:0",
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "WeSpeakerRunner":
        dev = torch.device(device)
        src = Path(model_path).resolve()
        if src.is_dir():
            cands = sorted(src.glob("*.safetensors")) + sorted(src.glob("*.bin")) + sorted(src.glob("*.pt")) + sorted(src.glob("*.ckpt"))
            if not cands:
                raise FileNotFoundError(f"No WeSpeaker checkpoint found in {src}")
            ckpt_file = cands[0]
        else:
            ckpt_file = src

        stamp(f"Loading WeSpeaker ResNet34-LM from {ckpt_file.name}")
        if ckpt_file.suffix.lower() == ".safetensors":
            with PinnedBulkLoader(dev) as bulk:
                _, hdr, _ = bulk.read_header(ckpt_file)
                raw_sd, _ = bulk.load_tensors_to_device(ckpt_file, list(hdr.keys()))
        else:
            try:
                raw_obj = torch.load(str(ckpt_file), map_location="cpu", weights_only=True)
            except Exception:
                # pyannote Lightning checkpoints pickle metadata objects (e.g. pyannote.audio.core.task.*)
                # alongside `state_dict`. Stub unknown metadata classes so loading stays zero-`pyannote`.
                import pickle

                class _DummyMeta:
                    def __init__(self, *args: Any, **kwargs: Any) -> None:
                        pass

                    def __setstate__(self, state: Any) -> None:
                        pass

                class _SafeMetaUnpickler(pickle.Unpickler):
                    def find_class(self, module: str, name: str) -> Any:
                        if module.startswith(("pyannote", "pytorch_lightning", "lightning")):
                            return _DummyMeta
                        return super().find_class(module, name)

                class _SafePickleModule:
                    Unpickler = _SafeMetaUnpickler
                    load = staticmethod(pickle.load)
                    loads = staticmethod(pickle.loads)
                    dump = staticmethod(pickle.dump)
                    dumps = staticmethod(pickle.dumps)

                raw_obj = torch.load(
                    str(ckpt_file),
                    map_location="cpu",
                    weights_only=False,
                    pickle_module=_SafePickleModule,
                )
            raw_sd = raw_obj.get("state_dict", raw_obj) if isinstance(raw_obj, dict) else raw_obj

        cleaned: dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            if not torch.is_tensor(v):
                continue
            nk = k[len("resnet.") :] if k.startswith("resnet.") else k
            cleaned[nk] = v.to(device=dev, dtype=torch.float32 if v.is_floating_point() else v.dtype)

        two_emb = "seg_2.weight" in cleaned
        embed_dim = int(cleaned["seg_1.weight"].shape[0]) if "seg_1.weight" in cleaned else 256
        m_channels = int(cleaned["conv1.weight"].shape[0]) if "conv1.weight" in cleaned else 32
        feat_dim = 80
        if "seg_1.weight" in cleaned:
            stats_dim = int(cleaned["seg_1.weight"].shape[1]) // 2
            feat_dim = max(8, (stats_dim // (m_channels * 8)) * 8)

        num_blocks = tuple(
            max(
                (int(k.split(".")[1]) for k in cleaned if k.startswith(f"layer{li}.") and k.split(".")[1].isdigit()),
                default=0,
            )
            + 1
            for li in (1, 2, 3, 4)
        )
        model = WeSpeakerResNet34(
            m_channels=m_channels,
            feat_dim=feat_dim,
            embed_dim=embed_dim,
            num_blocks=num_blocks,
            two_emb_layer=two_emb,
        )
        model.load_state_dict(cleaned, strict=True, assign=True)
        model.to(dev).eval()
        return cls(model, model_id=model_id, device=dev, num_mel_bins=feat_dim)

    @torch.inference_mode()
    def _compute_fbank(self, samples: np.ndarray) -> torch.Tensor:
        assert self._mel_filters is not None and self._hamming_window is not None
        wav = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32)).to(self.device)
        if wav.numel() < self.win_length:
            wav = F.pad(wav, (0, self.win_length - wav.numel()))
        # Kaldi-style scaling + preemphasis 0.97 + Hamming window
        wav = wav * 32768.0
        wav = torch.cat((wav[:1], wav[1:] - 0.97 * wav[:-1]), dim=0)
        stft = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self._hamming_window,
            center=False,
            return_complex=True,
        )
        power = stft.abs().pow(2.0)
        mel = torch.matmul(self._mel_filters, power)
        log_mel = torch.log(mel.clamp(min=1e-10)).transpose(0, 1)  # [T, M]
        # Global mean centering (matching WeSpeaker)
        return log_mel - log_mel.mean(dim=0, keepdim=True)

    @torch.inference_mode()
    def embed_waveforms(
        self,
        waveforms: list[np.ndarray],
        *,
        normalize: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> list[list[float]]:
        if not waveforms:
            return []
        with self._state_lock:
            self._active_requests += 1
        try:
            embeddings: list[list[float]] = []
            with self._lock:
                if self._sleeping:
                    raise RuntimeError("WeSpeakerRunner is sleeping; wake_up() before inference")
                for wav in waveforms:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    fb = self._compute_fbank(wav).unsqueeze(0)  # [1, T, M]
                    emb = self.model(fb).squeeze(0).float()
                    if normalize:
                        emb = F.normalize(emb, p=2, dim=-1)
                    embeddings.append(emb.cpu().tolist())
            with self._state_lock:
                self._embedded_clips += len(embeddings)
            return embeddings
        finally:
            with self._state_lock:
                self._active_requests = max(0, self._active_requests - 1)

    def embed_http(
        self,
        *,
        audio_sources: list[Path | bytes],
        normalize: bool = True,
        return_similarity: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        waveforms: list[np.ndarray] = []
        for src in audio_sources:
            raw = src.read_bytes() if isinstance(src, Path) else src
            samples, _dur = decode_audio_to_mono_16k(raw)
            waveforms.append(samples)
        embs = self.embed_waveforms(waveforms, normalize=normalize, cancel_event=cancel_event)
        out: dict[str, Any] = {
            "embeddings": embs,
            "dim": int(self.model.embed_dim),
        }
        if return_similarity and embs:
            mat = np.asarray(embs, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            unit = mat / np.clip(norms, 1e-8, None)
            sim = (unit @ unit.T).tolist()
            out["similarity"] = sim
        return out


__all__ = [
    "DEFAULT_WESPEAKER_MODEL_ID",
    "WeSpeakerResNet34",
    "WeSpeakerRunner",
]
