"""Live Decision media sweep. Sends only local LatentSync demos and Soundstage previews to Google."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from h3_app.gpt_image import read_dotenv
from h3_app.llm import decisions as d


PROMPTS = {
    "audio": ("Is speech audible?", "Is there background music?"),
    "image": ("Is a person visible?", "Does the image resemble a real photograph?"),
    "video": ("Is a face visible?", "Is the camera moving?"),
}


def samples(kind, tmp):
    if kind == "image":
        root = Path("h3_ui/soundstage/style_previews/nano_banana")
        return [d.media(p) for p in sorted(root.glob("*.jpg"))[::2][:8]]
    root = Path("h3/audio-tools-venv-src/latentsync/assets")
    audio = kind == "audio"
    suffix = "wav" if audio else "mp4"
    flags = (["-vn", "-ar", "16000", "-ac", "1"] if audio else
             ["-vf", "scale=-2:480,fps=15", "-c:v", "libx264", "-crf", "25", "-c:a", "aac", "-b:a", "48k"])
    blocks = []
    for i in range(8):
        source = root / f"demo{i % 3 + 1}_{kind}.{suffix}"
        out = tmp / f"{i}.{suffix}"
        subprocess.run(["ffmpeg", "-v", "error", "-ss", str(i // 3 * 3), "-i", str(source),
                        "-t", "3", "-map_metadata", "-1", *flags, str(out)], check=True)
        blocks.append(d.media(out, duration_s=3))
    return blocks


def sweep(kind, blocks, key, tier, rounds, combined):
    if len(blocks) != 8:
        raise SystemExit("Expected eight local samples")

    def ask(indices):
        inputs, questions = [], {}
        for i in indices:
            inputs.extend([d.text(f"Item {i + 1}:"), blocks[i]])
            for j, prompt in enumerate(PROMPTS[kind]):
                questions[f"i{i}_{j}"] = d.yes_no(f"Only for item {i + 1}: {prompt}")
        answers = d.decide(questions, inputs, key=key, timeout=90)
        if questions.keys() != answers.keys():
            raise SystemExit("Missing answers")
        return {k: d.yes_probability(v) for k, v in answers.items()}

    configs = [(1, w) for w in (1, 2, 4, 8)] + [(n, 1) for n in (2, 4, 8)]
    if combined:
        configs = [(4, 2), (2, 4), (8, 1)]
    results = {cfg: [] for cfg in configs}
    reference = {}
    print(kind, "warming eight connections", flush=True)
    for item in d.iter_batches(ask, [[i] for i in range(8)], key=key):
        reference.update(item)
    for r in range(rounds):
        offset = (r * 2) % len(configs)
        for size, workers in configs[offset:] + configs[:offset]:
            groups = [range(i, i + size) for i in range(0, 8, size)]
            # Exclude quota sleeps from measurements. Leave headroom for query formatting.
            reserve = max(5000, sum(d._estimate_block_media_tokens(b) for b in blocks) + 2000)
            while True:
                before = d.usage_stats()
                if before["tpm_used"] + reserve <= before["tpm_limit"] and before["rpm_used"] + 8 <= before["rpm_limit"]:
                    break
                time.sleep(0.5)
            start = time.perf_counter()
            actual = {}
            for item in d.iter_batches(ask, groups, key=key, max_parallel=workers):
                actual.update(item)
            elapsed = time.perf_counter() - start
            after = d.usage_stats()
            if after["errors"] != before["errors"] or after["requests"] - before["requests"] != len(groups):
                raise SystemExit("Request errors or retries invalidated run")
            flips = sum((v >= .5) != (reference[k] >= .5) for k, v in actual.items())
            delta = sum(abs(v - reference[k]) for k, v in actual.items()) / len(actual)
            row = [round(elapsed, 3), after["input_tokens"] - before["input_tokens"], flips, round(delta, 4)]
            results[size, workers].append(row)
            print(tier, kind, r, size, workers, *row, flush=True)
    for (size, workers), rows in results.items():
        print(json.dumps(dict(tier=tier, kind=kind, batch=size, workers=workers, rows=rows,
                              median_s=median(x[0] for x in rows))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", required=True, choices=d.TIERS)
    parser.add_argument("--rounds", type=int, choices=range(1, 4), default=3)
    parser.add_argument("--kind", choices=PROMPTS)
    parser.add_argument("--combined", action="store_true", help="Compare parallel groups of 2 and 4 against 8 together")
    args = parser.parse_args()
    env = read_dotenv()
    for var in ("GEMINI_FREE_API_KEY", "GEMINI_API_KEY"):
        os.environ.setdefault(var, env.get(var, ""))
    tier = args.tier
    name = "GEMINI_FREE_API_KEY" if tier == "free" else "GEMINI_API_KEY"
    with ExitStack() as stack:
        stack.enter_context(patch.object(d, "load_decision_settings", return_value=d.DecisionSettings(tier=tier)))
        key = d.key_or_none()
        if not key or key != os.environ[name].strip() or d.processing_tier(key) != tier:
            raise SystemExit("Missing or mismatched key")
        # Only change concurrency inside this isolated benchmark process.
        stack.enter_context(patch.dict(d.TIER_WORKERS, {tier: 8}))
        stack.enter_context(patch.dict(d._SLOTS, {tier: d._session_slots(8)}))
        try:
            with TemporaryDirectory() as tmp:
                for kind in ([args.kind] if args.kind else PROMPTS):
                    sweep(kind, samples(kind, Path(tmp)), key, tier, args.rounds, args.combined)
        except d.DecisionError as exc:
            raise SystemExit(f"Decision error HTTP {exc.status}, {type(exc.__cause__).__name__}") from None
        finally:
            usage = d.usage_stats()
            print(tier, usage["requests"], usage["input_tokens"], usage["estimated_cost_usd"], flush=True)


if __name__ == "__main__":
    main()
