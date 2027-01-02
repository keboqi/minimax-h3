"""Live Gemini Decision timing on synthetic input. Run with python -m scripts.benchmark_decisions --tier free."""
import argparse
import os
from statistics import median
from time import perf_counter
from unittest.mock import patch

from h3_app.gpt_image import read_dotenv
from h3_app.llm import decisions as d


def benchmark(tier, rounds):
    name = "GEMINI_FREE_API_KEY" if tier == "free" else "GEMINI_API_KEY"
    if not os.getenv(name, "").strip():
        raise SystemExit(f"Missing {name}. No fallback keys used.")
    settings = d.DecisionSettings(tier=tier)
    with patch.object(d, "load_decision_settings", return_value=settings):
        key = d.key_or_none()
        if key != os.environ[name].strip() or d.processing_tier(key) != tier:
            raise SystemExit("Decision disabled or selected key does not match requested tier.")
        questions = {f"box_{i}": d.yes_no(f"Is box {i} blue?") for i in range(1, 81)}
        shared = "Boxes numbered 1 through 40 are blue. Boxes 41 through 80 are red."
        timings = {"serial": [], "parallel": [], "batched": []}
        print(f"{tier}: {d.TIER_WORKERS[tier]} parallel workers", flush=True)
        try:
            d.decide({"warm": d.yes_no("Is box 1 blue?")}, shared, key=key, timeout=15)
            for n in range(rounds):
                modes = list(timings)
                for mode in modes[n % 3:] + modes[:n % 3]:
                    before = d.usage_stats()
                    start = perf_counter()
                    if mode == "serial":
                        answers = {}
                        for i in range(0, 80, 10):
                            group = dict(list(questions.items())[i:i + 10])
                            answers.update(d.decide(group, shared, key=key, timeout=20))
                    else:
                        answers = d.decide(questions, shared, key=key,
                                           chunk=10 if mode == "parallel" else d.DEFAULT_CHUNK, timeout=20)
                    elapsed = perf_counter() - start
                    after = d.usage_stats()
                    if answers.keys() != questions.keys() or after["errors"] != before["errors"]:
                        raise SystemExit("Incomplete answers or transport errors. Timing discarded.")
                    timings[mode].append(elapsed)
                    print(f"{mode}: {elapsed:.3f}s, {after['requests'] - before['requests']} calls, "
                          f"{after['input_tokens'] - before['input_tokens']} input tokens", flush=True)
        except d.DecisionError as exc:
            cause = type(exc.__cause__).__name__ if exc.__cause__ else "DecisionError"
            raise SystemExit(f"{tier}: HTTP status {exc.status}, {cause}") from None
        usage = d.usage_stats()
        print(f"Local run: {usage['rpd_used']} requests, {usage['input_tokens']} input tokens, "
              f"estimated cost ${usage['estimated_cost_usd']:.7f}")
        for mode, samples in timings.items():
            print(f"{mode} median {median(samples):.3f}s, {80 / median(samples):.1f} questions/s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Send synthetic questions to Google. Paid keys may incur charges.")
    parser.add_argument("--tier", choices=d.TIERS, required=True)
    parser.add_argument("--rounds", type=int, choices=range(1, 4), default=3)
    args = parser.parse_args()
    env = read_dotenv()
    for var in ("GEMINI_FREE_API_KEY", "GEMINI_API_KEY"):
        os.environ.setdefault(var, env.get(var, ""))
    benchmark(args.tier, args.rounds)
