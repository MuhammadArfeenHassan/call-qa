"""Run the evaluation: train the baseline, score a sample of test calls with an LLM, write a report.

Examples::

    python scripts/evaluate.py                                    # baseline only, no API key needed
    python scripts/evaluate.py --llm anthropic --model claude-haiku-5-5
    python scripts/evaluate.py --llm openai --model <OpenAI model name>
    python scripts/evaluate.py --llm openai --model <Gemini model name> \\
        --base-url https://generativelanguage.googleapis.com/v1beta/openai/ --api-key-env GEMINI_API_KEY
    python scripts/evaluate.py --llm openai --model llama3.1 --base-url http://localhost:11434/v1   # Ollama
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time

from .cards import build_system_prompt_with_cards, sample_per_intent
from .data import STEPS, load_abcd
from .evaluate import Scored, summarize, write_report
from .scorers import AnthropicClient, BaselineScorer, LLMScorer, OpenAICompatibleClient


def make_client(args):
    if args.llm == "anthropic":
        return AnthropicClient(args.model)
    if args.llm == "openai":
        return OpenAICompatibleClient(args.model, base_url=args.base_url, api_key_env=args.api_key_env)
    raise ValueError(f"unknown --llm {args.llm}")


def sample_calls(calls, n: int, seed: int):
    if not n or n >= len(calls):
        return list(calls)
    picked = random.Random(seed).sample(range(len(calls)), n)
    return [calls[i] for i in sorted(picked)]


def write_predictions(path: str, scored: Scored) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["call_id", "true_intent", "pred_intent", "true_steps", "pred_steps", "missed_steps",
                    "false_alarm_steps", "evidence", "error"])
        for c, p in zip(scored.calls, scored.preds):
            w.writerow([c.call_id, c.intent, p.intent, " ".join(sorted(c.steps)), " ".join(sorted(p.steps)),
                        " ".join(sorted(c.steps - p.steps)), " ".join(sorted(p.steps - c.steps)),
                        json.dumps(p.evidence, ensure_ascii=False), p.error])


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--n", type=int, default=300, help="test calls to score with the LLM (0 = all 1,004)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--llm", default="none", choices=["none", "anthropic", "openai"])
    ap.add_argument("--model", help="model name, e.g. claude-haiku-5-5")
    ap.add_argument("--base-url", help="for --llm openai: another OpenAI-compatible API (Gemini, Ollama, Groq...)")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY", help="env var holding the key for --llm openai")
    ap.add_argument("--workers", type=int, default=4, help="LLM requests in parallel")
    ap.add_argument("--retries", type=int, default=6, help="tries per LLM request, waiting 5-60 s between them")
    ap.add_argument("--price-in", type=float, help="USD per million input tokens, to report cost")
    ap.add_argument("--price-out", type=float, help="USD per million output tokens")
    ap.add_argument("--shots", type=int, default=0,
                    help="few-label experiment: also score with only this many labeled training calls per intent "
                         "(a baseline trained on them, and the LLM with procedure cards built from them)")
    args = ap.parse_args(argv)
    if args.llm != "none" and not args.model:
        ap.error("--model is required with --llm")
    return args


def main(argv=None, client=None) -> int:
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    data = load_abcd(args.data_dir)
    test_all = data.calls[args.split]
    test = sample_calls(test_all, args.n, args.seed)
    print(f"Loaded ABCD: {len(data.calls['train']):,} training calls, scoring {len(test):,} of {len(test_all):,} "
          f"{args.split} calls ({len(data.intents)} intents, {len(STEPS)} tracked steps)")

    print("Training the baseline (TF-IDF + logistic regression) ...")
    base = BaselineScorer().fit(data.calls["train"])
    scored = [Scored("baseline", test, base.predict(test))]
    base_all = summarize(Scored("baseline", test_all, base.predict(test_all)), data.required_steps)
    price = {}
    notes, few = [], []
    if args.shots:
        few = sample_per_intent(data.calls["train"], args.shots, args.seed)
        print(f"Few-label experiment: {len(few)} labeled training calls ({args.shots} per intent)")
        name_k = f"baseline-{args.shots}shot"
        scored.append(Scored(name_k, test, BaselineScorer().fit(few).predict(test)))
        notes.append(f"`{name_k}` and `+cards{args.shots}` use the same {len(few)} labeled training calls "
                     f"({args.shots} per intent, seed {args.seed}); `baseline` uses all {len(data.calls['train']):,}.")

    if args.llm != "none":
        name = f"{args.model}"
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
        print(f"Scoring with {name} (answers cached in {args.out}/cache/{slug}.jsonl) ...")
        client = client or make_client(args)
        llm = LLMScorer(client, name, data.intents,
                        cache_path=os.path.join(args.out, "cache", f"{slug}.jsonl"), workers=args.workers,
                        retries=args.retries)
        scored.append(Scored(name, test, llm.predict(test)))
        names = [name]
        if args.shots:
            name_c = f"{name}+cards{args.shots}"
            system = build_system_prompt_with_cards(data.intents, few)
            print(f"Scoring with {name_c} (prompt about {len(system) // 4:,} tokens; answers cached in "
                  f"{args.out}/cache/{slug}_cards{args.shots}_seed{args.seed}.jsonl) ...")
            llm_c = LLMScorer(client, name_c, data.intents, system=system, workers=args.workers, retries=args.retries,
                              cache_path=os.path.join(args.out, "cache", f"{slug}_cards{args.shots}_seed{args.seed}.jsonl"))
            scored.append(Scored(name_c, test, llm_c.predict(test)))
            names.append(name_c)
        if args.price_in is not None and args.price_out is not None:
            for n in names:
                price[n] = (args.price_in, args.price_out)

    tag = "_".join(re.sub(r"[^A-Za-z0-9._-]+", "_", s.name) for s in scored)
    report = os.path.join(args.out, f"report_{tag}_n{len(test)}.md")
    idx = {s.name: i for i, s in enumerate(scored)}
    comparisons = [(0, i) for i in range(1, len(scored))]
    cards = [s.name for s in scored if "+cards" in s.name]
    if cards:  # the questions the experiment asks: do cards beat zero-shot, and the baseline on the same labels?
        c = idx[cards[0]]
        comparisons = [(c - 1, c), (idx[f"baseline-{args.shots}shot"], c), (0, c), (0, c - 1)]
    write_report(report, scored, data.required_steps, all_calls_baseline=base_all, price=price,
                 comparisons=comparisons, notes=notes)
    for s in scored:
        write_predictions(os.path.join(args.out, f"predictions_{re.sub(r'[^A-Za-z0-9._+-]+', '_', s.name)}.csv"), s)

    print()
    for s in scored:
        failed = [p for p in s.preds if p.error and not p.error.startswith(("no JSON", "invalid JSON", "JSON is", "intent not"))]
        if failed:
            kinds = sorted({p.error.split(":")[0] for p in failed})
            print(f"  WARNING: {len(failed)} {s.name} requests failed ({', '.join(kinds)}) and count as wrong answers.")
            print("           Run the same command again to retry only those (answers so far are cached).")
            if any("RateLimit" in k or "429" in k for k in kinds):
                print("           If they fail again right away, the daily free-tier quota is used up: try after it resets.")
    for s in scored:
        m = summarize(s, data.required_steps)
        print(f"  {m['scorer']:24s} intent {m['intent_accuracy']:.1%}  steps F1 {m['steps_micro_f1']:.1%}  "
              f"scorecard agrees {m['scorecard_agreement']:.1%}  unusable answers {m['unusable_answers']}")
    print(f"\nReport: {report}  ({time.time() - t0:.0f}s)")
    return 0
