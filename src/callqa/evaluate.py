"""Compare scorers against ABCD's ground truth and write a readable report.

Three questions, each with a number:

1. **Intent**: did it say what the call was about? (accuracy and macro-F1 over 55 intents)
2. **Steps**: did it say what the agent did? (precision and recall per step, against the
   system log the scorer never saw)
3. **Scorecard**: did it flag the right calls? A QA scorecard checks the steps the guide
   requires for the call's intent and flags calls with a required step missing. The
   predicted scorecard (predicted intent + predicted steps) is compared with the true one.

Every comparison between two scorers uses the same calls, with a paired bootstrap so a
difference can be told apart from noise.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass

import numpy as np

from .data import STEPS, Call
from .scorers import Prediction


@dataclass
class Scored:
    name: str
    calls: list[Call]
    preds: list[Prediction]

    def __post_init__(self):
        ids = [c.call_id for c in self.calls]
        if ids != [p.call_id for p in self.preds]:
            raise ValueError("predictions are not aligned with calls")


# ------------------------------------------------------------------ per-call outcomes


def _intent_hits(s: Scored) -> np.ndarray:
    return np.array([c.intent == p.intent for c, p in zip(s.calls, s.preds)], dtype=float)


def _step_counts(s: Scored, steps=STEPS) -> np.ndarray:
    """Per call: [true positives, false positives, false negatives] over all tracked steps."""
    out = np.zeros((len(s.calls), 3))
    for i, (c, p) in enumerate(zip(s.calls, s.preds)):
        truth, pred = c.steps & set(steps), p.steps & set(steps)
        out[i] = len(truth & pred), len(pred - truth), len(truth - pred)
    return out


def _f1(tp, fp, fn) -> float:
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0


def missing_required(intent: str, steps: frozenset, required: dict[str, list[str]]) -> frozenset:
    return frozenset(r for r in required.get(intent, []) if r not in steps)


def _scorecard_hits(s: Scored, required) -> np.ndarray:
    """Per call: does the predicted 'required step missing?' flag match the true one?"""
    out = []
    for c, p in zip(s.calls, s.preds):
        truth = bool(missing_required(c.intent, c.steps, required))
        pred = bool(missing_required(p.intent, p.steps, required))
        out.append(truth == pred)
    return np.array(out, dtype=float)


# ------------------------------------------------------------------ summaries


def summarize(s: Scored, required: dict[str, list[str]]) -> dict:
    from sklearn.metrics import f1_score

    y_true = [c.intent for c in s.calls]
    y_pred = [p.intent for p in s.preds]
    labels = sorted(set(y_true))
    flow_of = {c.intent: c.flow for c in s.calls}
    counts = _step_counts(s).sum(axis=0)
    tp, fp, fn = counts
    exact = np.mean([c.steps == (p.steps & set(STEPS)) for c, p in zip(s.calls, s.preds)])
    flags_true = np.array([bool(missing_required(c.intent, c.steps, required)) for c in s.calls])
    flags_pred = np.array([bool(missing_required(p.intent, p.steps, required)) for p in s.preds])
    n_flag_true = int(flags_true.sum())
    return {
        "scorer": s.name,
        "calls": len(s.calls),
        "intent_accuracy": float(_intent_hits(s).mean()),
        "intent_macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "area_accuracy": float(np.mean([flow_of.get(p.intent) == c.flow for c, p in zip(s.calls, s.preds)])),
        "steps_precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "steps_recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "steps_micro_f1": float(_f1(tp, fp, fn)),
        "steps_all_right": float(exact),
        "scorecard_agreement": float(_scorecard_hits(s, required).mean()),
        "flagged_true": n_flag_true,
        "flagged_pred": int(flags_pred.sum()),
        "flag_recall": float((flags_true & flags_pred).sum() / n_flag_true) if n_flag_true else 1.0,
        "flag_precision": float((flags_true & flags_pred).sum() / flags_pred.sum()) if flags_pred.sum() else 1.0,
        "unusable_answers": int(sum(1 for p in s.preds if p.error)),
        "input_tokens": int(sum(p.input_tokens for p in s.preds)),
        "output_tokens": int(sum(p.output_tokens for p in s.preds)),
        "seconds_per_call": float(np.mean([p.seconds for p in s.preds])) if s.preds else 0.0,
    }


def per_step(s: Scored) -> list[dict]:
    rows = []
    for step in STEPS:
        tp = sum(1 for c, p in zip(s.calls, s.preds) if step in c.steps and step in p.steps)
        fp = sum(1 for c, p in zip(s.calls, s.preds) if step not in c.steps and step in p.steps)
        fn = sum(1 for c, p in zip(s.calls, s.preds) if step in c.steps and step not in p.steps)
        rows.append({
            "step": step, "happened": tp + fn,
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "f1": _f1(tp, fp, fn) if tp + fn else float("nan"),
            "false_alarms": fp, "missed": fn,
        })
    return rows


def confused_intents(s: Scored, top: int = 8) -> list[tuple[str, str, int]]:
    pairs = collections.Counter((c.intent, p.intent) for c, p in zip(s.calls, s.preds) if c.intent != p.intent)
    return [(a, b, n) for (a, b), n in pairs.most_common(top)]


def paired_bootstrap(a: Scored, b: Scored, required, n_boot: int = 2000, seed: int = 0) -> dict:
    """Difference b - a on the same calls, with a 95% interval from resampling calls."""
    if [c.call_id for c in a.calls] != [c.call_id for c in b.calls]:
        raise ValueError("scorers must be compared on the same calls")
    rng = np.random.default_rng(seed)
    n = len(a.calls)
    ia, ib = _intent_hits(a), _intent_hits(b)
    sa, sb = _step_counts(a), _step_counts(b)
    ka, kb = _scorecard_hits(a, required), _scorecard_hits(b, required)

    def f1_of(counts):
        tp, fp, fn = counts.sum(axis=0)
        return _f1(tp, fp, fn)

    stats = {"intent_accuracy": [], "steps_micro_f1": [], "scorecard_agreement": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        stats["intent_accuracy"].append(ib[idx].mean() - ia[idx].mean())
        stats["steps_micro_f1"].append(f1_of(sb[idx]) - f1_of(sa[idx]))
        stats["scorecard_agreement"].append(kb[idx].mean() - ka[idx].mean())
    point = {
        "intent_accuracy": ib.mean() - ia.mean(),
        "steps_micro_f1": f1_of(sb) - f1_of(sa),
        "scorecard_agreement": kb.mean() - ka.mean(),
    }
    return {k: (float(point[k]), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in stats.items()}


def step_failures(s: Scored, step: str, kind: str = "missed", limit: int = 3) -> list[dict]:
    """Examples to read: calls where ``step`` was missed (in the log, not predicted) or a false alarm."""
    out = []
    for c, p in zip(s.calls, s.preds):
        hit = (step in c.steps and step not in p.steps) if kind == "missed" else (step in p.steps and step not in c.steps)
        if hit:
            out.append({"call_id": c.call_id, "intent": c.intent, "evidence": p.evidence.get(step, ""),
                        "log": list(c.actions)})
            if len(out) >= limit:
                break
    return out


# ------------------------------------------------------------------ report


def _pct(x: float) -> str:
    return "n/a" if x != x else f"{100 * x:.1f}%"


def write_report(path: str, scored: list[Scored], required, all_calls_baseline: dict | None = None,
                 price: dict | None = None, comparisons: list[tuple[int, int]] | None = None,
                 notes: list[str] | None = None) -> str:
    """``comparisons``: (a, b) index pairs into ``scored`` to test b - a (default: each vs the first)."""
    sums = [summarize(s, required) for s in scored]
    lines = [f"# Call scoring results\n", f"{sums[0]['calls']} test calls, same calls for every scorer.\n"]
    lines += [f"{n}\n" for n in (notes or [])]
    lines += [
        "| Scorer | Intent accuracy | Intent macro-F1 | Area accuracy | Steps precision | Steps recall | Steps F1 "
        "| All steps right | Scorecard agrees | Unusable answers |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in sums:
        lines.append(
            f"| {m['scorer']} | {_pct(m['intent_accuracy'])} | {_pct(m['intent_macro_f1'])} | {_pct(m['area_accuracy'])} "
            f"| {_pct(m['steps_precision'])} | {_pct(m['steps_recall'])} | {_pct(m['steps_micro_f1'])} "
            f"| {_pct(m['steps_all_right'])} | {_pct(m['scorecard_agreement'])} | {m['unusable_answers']} |"
        )
    if all_calls_baseline:
        m = all_calls_baseline
        lines.append(f"\nBaseline on all {m['calls']} test calls: intent accuracy {_pct(m['intent_accuracy'])}, "
                     f"steps F1 {_pct(m['steps_micro_f1'])}, scorecard agrees {_pct(m['scorecard_agreement'])}.")

    m0 = sums[0]
    lines += [
        "\n## Scorecard flags\n",
        f"The guide lists the steps each intent needs. By the system log, **{m0['flagged_true']} of {m0['calls']}** "
        "calls are missing at least one of them.\n",
        "| Scorer | Calls flagged | Flag recall (true gaps caught) | Flag precision (flags that are real) |",
        "|---|---|---|---|",
    ]
    for m in sums:
        lines.append(f"| {m['scorer']} | {m['flagged_pred']} | {_pct(m['flag_recall'])} | {_pct(m['flag_precision'])} |")

    if len(scored) > 1:
        lines += ["\n## Is the difference real?\n", "Paired bootstrap over calls, 95% interval (second minus first).\n",
                  "| Comparison | Intent accuracy | Steps F1 | Scorecard agreement |", "|---|---|---|---|"]
        for ia, ib in comparisons or [(0, i) for i in range(1, len(scored))]:
            d = paired_bootstrap(scored[ia], scored[ib], required)
            cells = [f"{100*v[0]:+.1f} pts [{100*v[1]:+.1f}, {100*v[2]:+.1f}]" for v in
                     (d["intent_accuracy"], d["steps_micro_f1"], d["scorecard_agreement"])]
            lines.append(f"| {scored[ib].name} vs {scored[ia].name} | " + " | ".join(cells) + " |")

    for s, m in zip(scored, sums):
        lines += [f"\n## {s.name}: step by step\n",
                  "| Step | Happened | Precision | Recall | F1 | False alarms | Missed |", "|---|---|---|---|---|---|---|"]
        for r in per_step(s):
            lines.append(f"| `{r['step']}` | {r['happened']} | {_pct(r['precision'])} | {_pct(r['recall'])} "
                         f"| {_pct(r['f1'])} | {r['false_alarms']} | {r['missed']} |")
        lines += [f"\nMost confused intents (true -> predicted):\n"]
        lines += [f"- `{a}` -> `{b}`: {n}" for a, b, n in confused_intents(s)] or ["- none"]
        if m["input_tokens"]:
            cost = ""
            if price and price.get(s.name):
                pin, pout = price[s.name]
                usd = m["input_tokens"] / 1e6 * pin + m["output_tokens"] / 1e6 * pout
                cost = f", about ${usd:.2f} (${1000 * usd / m['calls']:.2f} per 1,000 calls)"
            lines.append(f"\nTokens: {m['input_tokens']:,} in, {m['output_tokens']:,} out{cost}; "
                         f"{m['seconds_per_call']:.1f} s per call.")
        errs = collections.Counter(p.error.split(":")[0] for p in s.preds if p.error)
        if errs:
            lines.append("\nUnusable answers: " + ", ".join(f"{k} ({v})" for k, v in errs.items()))

    text = "\n".join(lines) + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return text
