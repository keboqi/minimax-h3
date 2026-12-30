"""Fast-startup CLI entrypoint for `h3-serve` (`python -m h3_app.serve ...`).

Launches `ColdPrefetcher` before `import torch` when cold-booting an eager model on Linux/Modal,
binds a single `ModelSupervisor` CUDA context, registers `--model` / `--models` specs (eager or lazy),
writes `h3_serve_hot_files.json` prior to opening `/health`, and runs `uvicorn`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time


def _peek_cli_values(argv: list[str], flag: str) -> list[str]:
    vals: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == flag and i + 1 < len(argv):
            vals.append(argv[i + 1])
            i += 2
            continue
        if tok.startswith(flag + "="):
            vals.append(tok.split("=", 1)[1])
        i += 1
    return vals


def parse_model_entry(entry: str) -> tuple[str, str, str]:
    """Parse `[kind:]model_id=path` or `path` into `(kind, model_id, raw_path)`."""
    raw = str(entry or "").strip()
    if not raw:
        raise ValueError("Empty --model specification")
    if "=" in raw:
        lhs, rhs = raw.split("=", 1)
        lhs = lhs.strip()
        rhs = rhs.strip()
        if ":" in lhs:
            kind, mid = lhs.split(":", 1)
            return kind.strip().lower(), mid.strip(), rhs
        return "", lhs, rhs
    return "", raw, raw


def _collect_early_model_paths(raw_argv: list[str]) -> list[str]:
    paths: list[str] = []
    for p in _peek_cli_values(raw_argv, "--model-path"):
        if p.strip():
            paths.append(p.strip())
    for m_entry in _peek_cli_values(raw_argv, "--model"):
        try:
            _, _, raw_p = parse_model_entry(m_entry)
            if raw_p:
                paths.append(raw_p)
        except ValueError:
            continue
    for csv_entry in _peek_cli_values(raw_argv, "--models"):
        for item in csv_entry.split(","):
            if not item.strip():
                continue
            try:
                _, _, raw_p = parse_model_entry(item)
                if raw_p:
                    paths.append(raw_p)
            except ValueError:
                continue
    return paths


def _resolve_model_options_for_spec(
    extra_model_opts: dict[str, object],
    *,
    model_id: str,
    kind: str,
    all_model_ids: set[str],
    all_kinds: set[str],
) -> dict[str, object]:
    if not extra_model_opts:
        return {}
    known_scopes = all_model_ids | all_kinds | {"*"}
    is_scoped = all(isinstance(v, dict) for v in extra_model_opts.values()) and any(
        k in known_scopes for k in extra_model_opts
    )
    if not is_scoped:
        return dict(extra_model_opts)
    merged: dict[str, object] = {}
    for key in ("*", kind, model_id):
        sub = extra_model_opts.get(key)
        if isinstance(sub, dict):
            merged.update(sub)
    return merged


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from . import DEFAULT_H3_SERVE_HOST, DEFAULT_H3_SERVE_PORT

    parser = argparse.ArgumentParser(description="Unified lightweight multi-model serving engine (h3-serve)")
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help="Model spec `[kind:]model_id=local_path_or_repo` (repeatable)",
    )
    parser.add_argument(
        "--models",
        default="",
        help="Comma-separated `[kind:]model_id=local_path_or_repo` specs",
    )
    # Backward-compatible single-model flags (matches `drama3-serve` / `moss-serve` CLI usage)
    parser.add_argument("--model-path", default="", help="Optional primary checkpoint folder or cached HF repo ID")
    parser.add_argument("--model-id", default="", help="Served model ID for --model-path")
    parser.add_argument("--model-kind", default="", help="Explicit runner kind for --model-path")
    parser.add_argument("--model-options", default="", help="JSON dict of model-specific runner options")
    parser.add_argument("--estimated-footprint-mib", type=float, default=0.0, help="Estimated VRAM footprint (MiB)")
    parser.add_argument("--lazy", action="store_true", help="Register CLI models lazily without loading at startup")
    parser.add_argument("--host", default=DEFAULT_H3_SERVE_HOST)
    parser.add_argument("--port", type=int, default=int(os.environ.get("H3_SERVE_PORT", str(DEFAULT_H3_SERVE_PORT))))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--safety-margin-mib", type=float, default=1024.0)
    parser.add_argument("--prefill-reserve-mib", type=float, default=256.0, help="Temporary VRAM budget per slot admission")
    parser.add_argument("--max-streams", type=int, default=0, help="Override per-model max_streams when > 0")
    parser.add_argument("--max-seq-len", type=int, default=0)
    parser.add_argument("--prefix-cache-entries", type=int, default=-1, help="Override prefix cache size when >= 0")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--allowed-media-dir", action="append", default=[], help="Allowed local media root (repeatable)")
    parser.add_argument("--restrict-media-paths", action="store_true")
    parser.add_argument("--no-dynamic-register", action="store_true")
    parser.add_argument("--no-cuda-graphs", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    t_boot = time.monotonic()
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # Pre-import cold-disk page-cache check & prefetcher (before `import torch`)
    from .io import ColdPrefetcher, is_file_page_cached, save_hot_files_manifest

    early_cache_vals = _peek_cli_values(raw_argv, "--cache-dir")
    raw_cache_env = early_cache_vals[-1] if early_cache_vals else os.environ.get("H3_SERVE_CACHE", "")
    early_cache_dir = Path(raw_cache_env).expanduser().resolve() if raw_cache_env else None
    raw_compile_env = os.environ.get("H3_SERVE_COMPILE_CACHE", "").strip()
    early_compile_dir = Path(raw_compile_env).expanduser().resolve() if raw_compile_env else early_cache_dir

    early_paths = _collect_early_model_paths(raw_argv)
    prefetcher: ColdPrefetcher | None = None
    page_cached = False
    if early_paths and "--lazy" not in raw_argv:
        cand_dirs: list[Path] = []
        seen_resolved: set[Path] = set()
        all_local_dirs = True
        for raw_p in early_paths:
            cand_dir = Path(raw_p).expanduser()
            if cand_dir.is_dir():
                resolved_cand = cand_dir.resolve()
                if resolved_cand not in seen_resolved:
                    seen_resolved.add(resolved_cand)
                    cand_dirs.append(cand_dir)
            else:
                all_local_dirs = False
        if cand_dirs:
            if all_local_dirs:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
            uncached_dirs: list[Path] = []
            for cand_dir in cand_dirs:
                probe_shard = next(iter(sorted(cand_dir.glob("*.safetensors"))), cand_dir / "config.json")
                if not is_file_page_cached(probe_shard):
                    uncached_dirs.append(cand_dir)
            page_cached = not uncached_dirs
            fast_ok = os.environ.get("H3_SERVE_FAST_STARTUP", "1").strip().lower() not in {"0", "false", "no", "off"}
            if fast_ok and uncached_dirs and sys.platform.startswith("linux"):
                prefetcher = ColdPrefetcher(uncached_dirs, early_cache_dir, compile_cache_dir=early_compile_dir)

    try:
        import torch
        import uvicorn

        from .app import build_h3_serve_app
        from .memory import ModelSupervisor
        from .registry import (
            ModelSpec,
            default_estimated_footprint_mib,
            infer_model_kind,
            register_model_spec,
            resolve_checkpoint_target,
        )

        args = parse_args(raw_argv)
        t_imports = time.monotonic() - t_boot

        if prefetcher is not None:
            s1_gib, s2_gib = prefetcher.stop()
            prefetcher = None
            print(
                f"[h3-serve] Cold prefetcher warmed {s1_gib:.2f} GiB runtime libs + {s2_gib:.2f} GiB weights",
                flush=True,
            )

        dev = torch.device(args.device)
        if dev.type == "cuda":
            torch.cuda.set_device(dev)

        cache_dir = args.cache_dir.expanduser().resolve() if args.cache_dir else early_cache_dir
        supervisor = ModelSupervisor(
            device=dev, safety_margin_mib=args.safety_margin_mib, prefill_reserve_mib=args.prefill_reserve_mib,
        )

        raw_specs: list[tuple[str, str, str]] = []
        if args.model_path:
            mid = args.model_id or args.model_path
            raw_specs.append((args.model_kind.strip().lower(), mid, args.model_path))
        for item in args.model:
            raw_specs.append(parse_model_entry(item))
        if args.models.strip():
            for item in args.models.split(","):
                if item.strip():
                    raw_specs.append(parse_model_entry(item))

        def _stamp(msg: str) -> None:
            print(f"[h3-serve] +{time.monotonic() - t_boot:6.2f}s  {msg}", flush=True)

        extra_model_opts: dict[str, object] = {}
        if args.model_options.strip():
            parsed_opts = json.loads(args.model_options)
            if not isinstance(parsed_opts, dict):
                raise SystemExit("[h3-serve] --model-options must encode a JSON object")
            extra_model_opts = dict(parsed_opts)

        resolved_specs: list[tuple[str, str, Path]] = []
        for raw_kind, model_id, raw_path in raw_specs:
            resolved_dir = resolve_checkpoint_target(raw_path, kind=raw_kind)
            if resolved_dir is None:
                raise SystemExit(f"[h3-serve] Checkpoint directory is incomplete or missing: {raw_path}")
            kind = raw_kind or infer_model_kind(model_id, resolved_dir)
            resolved_specs.append((kind, model_id, resolved_dir))

        all_spec_ids = {mid for _, mid, _ in resolved_specs}
        all_spec_kinds = {k for k, _, _ in resolved_specs}
        model_kinds: dict[str, str] = {}
        eager_ids: list[str] = []
        for idx, (kind, model_id, resolved_dir) in enumerate(resolved_specs):
            opts: dict[str, object] = {
                "cuda_graphs": not args.no_cuda_graphs,
            }
            if int(args.max_streams) > 0:
                opts["max_streams"] = int(args.max_streams)
            if int(args.prefix_cache_entries) >= 0:
                opts["prefix_cache_entries"] = int(args.prefix_cache_entries)
            if int(args.max_seq_len) > 0:
                opts["max_seq_len"] = int(args.max_seq_len)
            if cache_dir is not None:
                opts["cache_dir"] = str(cache_dir)
            if extra_model_opts:
                opts.update(
                    _resolve_model_options_for_spec(
                        extra_model_opts,
                        model_id=model_id,
                        kind=kind,
                        all_model_ids=all_spec_ids,
                        all_kinds=all_spec_kinds,
                    )
                )
            est_mib = (
                float(args.estimated_footprint_mib)
                if (len(resolved_specs) == 1 and idx == 0 and float(args.estimated_footprint_mib) > 0.0)
                else default_estimated_footprint_mib(kind, resolved_dir)
            )
            spec = ModelSpec(
                model_id=model_id,
                kind=kind,
                model_path=resolved_dir,
                estimated_footprint_mib=est_mib,
                options=opts,
            )
            register_model_spec(supervisor, spec, default_cache_dir=cache_dir, stamp=_stamp)
            model_kinds[model_id] = kind
            eager_ids.append(model_id)

        t_load0 = time.monotonic()
        if not args.lazy:
            for mid in eager_ids:
                supervisor.acquire(mid)
        load_s = time.monotonic() - t_load0
        total_s = time.monotonic() - t_boot
        mode = "warm-cache" if page_cached else "cold-disk"
        print(
            f"[h3-serve] Ready in {total_s:.2f}s ({mode}: imports={t_imports:.2f}s, load={load_s:.2f}s, "
            f"models={list(model_kinds) or 'dynamic'}) on http://{args.host}:{args.port}",
            flush=True,
        )
        save_hot_files_manifest(early_compile_dir or cache_dir)

        allowed_dirs = [Path(p) for p in args.allowed_media_dir if str(p).strip()]
        app = build_h3_serve_app(
            supervisor,
            model_kinds=model_kinds,
            allowed_media_dirs=allowed_dirs,
            restrict_media_paths=bool(args.restrict_media_paths or allowed_dirs),
            default_cache_dir=cache_dir,
            allow_dynamic_register=not args.no_dynamic_register,
        )
        try:
            uvicorn.run(app, host=args.host, port=int(args.port), log_level="warning")
        finally:
            supervisor.stop_all()
    finally:
        if prefetcher is not None:
            prefetcher.stop()


if __name__ == "__main__":
    main()
