"""Shared pinned-RAM offload/restore and tokenizer helpers for `h3-serve` model runners."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable

import torch

from ..memory import (
    offload_tensor_refs_to_cpu,
    restore_tensor_refs_to_device as _restore_refs_to_device,
)


@contextmanager
def vision_stream(stream: torch.cuda.Stream | None):
    """Keep independent vision runners off the shared default stream."""
    if stream is None:
        yield
        return
    stream.wait_stream(torch.cuda.current_stream(stream.device))
    with torch.cuda.stream(stream):
        try:
            yield
        finally:
            # Drain outstanding kernels before sleep/offload, including on cancellation.
            stream.synchronize()


def _module_tensor_refs(module: torch.nn.Module) -> list[tuple[dict[str, Any], str]]:
    """Collect `(owner_dict, key)` refs for every parameter and buffer in `module`."""
    refs: list[tuple[dict[str, Any], str]] = []
    for sub in module.modules():
        for k, v in sub._parameters.items():
            if torch.is_tensor(v):
                refs.append((sub._parameters, k))
        for k, v in sub._buffers.items():
            if torch.is_tensor(v):
                refs.append((sub._buffers, k))
    return refs


def offload_module_to_pinned_cpu(module: torch.nn.Module, device: torch.device) -> float:
    """Move all parameters & buffers of `module` into pinned host RAM, returning GiB moved."""
    cpu_dev = torch.device("cpu")
    use_pin = device.type == "cuda"
    moved_bytes = 0
    seen: dict[int, torch.Tensor] = {}
    for container, key in _module_tensor_refs(module):
        t = container[key]
        if t.device.type == "cpu":
            continue
        ptr = t.data_ptr()
        cached = seen.get(ptr)
        if cached is not None:
            container[key] = (
                torch.nn.Parameter(cached, requires_grad=False) if isinstance(t, torch.nn.Parameter) else cached
            )
            continue
        moved_bytes += t.numel() * t.element_size()
        cpu_t = t.detach().to(cpu_dev, copy=True)
        if use_pin:
            try:
                cpu_t = cpu_t.pin_memory()
            except RuntimeError:
                pass
        seen[ptr] = cpu_t
        container[key] = torch.nn.Parameter(cpu_t, requires_grad=False) if isinstance(t, torch.nn.Parameter) else cpu_t
    return moved_bytes / float(1 << 30)


def restore_module_to_device(module: torch.nn.Module, device: torch.device) -> None:
    """Restore all parameters & buffers of `module` back onto `device` via non-blocking DMA."""
    non_blocking = device.type == "cuda"
    seen: dict[int, torch.Tensor] = {}
    for container, key in _module_tensor_refs(module):
        t = container[key]
        if t.device == device:
            continue
        ptr = t.data_ptr()
        cached = seen.get(ptr)
        if cached is not None:
            container[key] = (
                torch.nn.Parameter(cached, requires_grad=False) if isinstance(t, torch.nn.Parameter) else cached
            )
            continue
        gpu_t = t.to(device, non_blocking=non_blocking)
        seen[ptr] = gpu_t
        container[key] = torch.nn.Parameter(gpu_t, requires_grad=False) if isinstance(t, torch.nn.Parameter) else gpu_t


def offload_tensor_refs_to_pinned_cpu(
    refs: Iterable[tuple[Any, Any]],
    device: torch.device,
) -> float:
    """Move `(owner, attr_or_index)` tensor attributes into pinned host RAM (preserving tied pointers)."""
    return offload_tensor_refs_to_cpu(refs, device, pin=True, sync_and_empty_cache=False)


def restore_tensor_refs_to_device(
    refs: Iterable[tuple[Any, Any]],
    device: torch.device,
) -> None:
    """Restore `(owner, attr_or_index)` tensor attributes onto `device` via non-blocking DMA."""
    _restore_refs_to_device(refs, device, sync=False)


def cuda_sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def cuda_sync_and_empty_cache(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


def load_hf_tokenizer(
    model_dir: Path,
    *,
    skip_special_tokens: bool = True,
) -> tuple[Callable[[str], list[int]], Callable[[list[int]], str]]:
    """Load a HuggingFace `tokenizer.json` directly via `tokenizers.Tokenizer` (zero `transformers`)."""
    from tokenizers import Tokenizer

    tok_path = Path(model_dir) / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"Missing tokenizer.json in {model_dir}")
    tok = Tokenizer.from_file(str(tok_path))
    if not hasattr(tok, "encode") and hasattr(tok, "compile"):
        tok = tok.compile()

    def encode_fn(text: str) -> list[int]:
        return list(tok.encode(text, add_special_tokens=False).ids)

    def decode_fn(ids: list[int]) -> str:
        return tok.decode(ids, skip_special_tokens=skip_special_tokens)

    return encode_fn, decode_fn


__all__ = [
    "cuda_sync",
    "cuda_sync_and_empty_cache",
    "load_hf_tokenizer",
    "offload_module_to_pinned_cpu",
    "offload_tensor_refs_to_pinned_cpu",
    "restore_module_to_device",
    "restore_tensor_refs_to_device",
]
