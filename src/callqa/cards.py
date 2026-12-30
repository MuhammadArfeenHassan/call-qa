"""Procedure cards: what a few labeled calls can teach an LLM about this company's conventions.

The zero-shot LLM understands the chats but not the store's internal habits: which screen the
agent uses to check identity in which procedure, when a reason is logged and when it isn't.
Those habits are in the labeled calls. Pasting whole calls into the prompt would cost about
550 tokens each, so a few per intent would add ~90K tokens to every request. Instead, cards
compress k labeled calls per intent into two short sections:

* **Procedures**: for each intent, the steps agents logged in most of its k calls
  ("usually"), and the ones they logged in some ("sometimes").
* **What each step looks like**: for each step, two real exchanges (the agent's last message
  and the customer's reply) just before agents logged it, taken from different intents.

Everything comes from the training split only.
"""

from __future__ import annotations

import collections
import random

from .data import STEPS, Call, Intent
from .scorers import build_system_prompt


def sample_per_intent(train: list[Call], k: int, seed: int = 0) -> list[Call]:
    """k random training calls per intent (fewer if an intent has fewer)."""
    by_intent: dict[str, list[Call]] = collections.defaultdict(list)
    for c in train:
        by_intent[c.intent].append(c)
    rng = random.Random(seed)
    picked = []
    for intent in sorted(by_intent):
        calls = by_intent[intent]
        picked += rng.sample(calls, min(k, len(calls)))
    return sorted(picked, key=lambda c: int(c.call_id))


def _clip(text: str, words: int = 22) -> str:
    w = text.strip().split()
    return " ".join(w[:words]) + (" ..." if len(w) > words else "")


def exchange_before(call: Call, position: int) -> tuple[str, str] | None:
    """The agent's last message and the customer's last message before ``position`` turns."""
    agent = next((t for s, t in reversed(call.turns[:position]) if s == "agent"), None)
    customer = next((t for s, t in reversed(call.turns[:position]) if s == "customer"), None)
    if not agent:
        return None
    return agent, customer or ""


def procedures(calls: list[Call]) -> dict[str, tuple[list[str], list[str]]]:
    """intent -> (steps logged in at least half its calls, steps logged in some)."""
    out = {}
    by_intent: dict[str, list[Call]] = collections.defaultdict(list)
    for c in calls:
        by_intent[c.intent].append(c)
    order = list(STEPS)
    for intent, cs in by_intent.items():
        counts = collections.Counter(s for c in cs for s in c.steps)
        usual = [s for s in order if counts[s] * 2 >= len(cs) and counts[s]]
        some = [s for s in order if counts[s] and s not in usual]
        out[intent] = (usual, some)
    return out


def step_examples(calls: list[Call], per_step: int = 2) -> dict[str, list[tuple[str, str, str]]]:
    """step -> [(intent, agent message, customer message)], from different intents where possible."""
    out: dict[str, list[tuple[str, str, str]]] = {s: [] for s in STEPS}
    used: dict[str, set] = {s: set() for s in STEPS}
    for second_pass in (False, True):  # first prefer new intents, then allow repeats
        for c in calls:
            for action, pos in zip(c.actions, c.action_at):
                if action not in STEPS or len(out[action]) >= per_step:
                    continue
                if not second_pass and c.intent in used[action]:
                    continue
                ex = exchange_before(c, pos)
                if ex and (c.intent, *ex) not in out[action]:
                    out[action].append((c.intent, *ex))
                    used[action].add(c.intent)
    return out


def build_cards(calls: list[Call], intents: list[Intent], per_step: int = 2) -> str:
    procs = procedures(calls)
    examples = step_examples(calls, per_step)
    lines = [
        f"HOW THIS STORE'S AGENTS WORK (from {len(calls)} reviewed chats).",
        "Agents log steps in the store's systems following fixed procedures. Similar-sounding steps are "
        "different actions here: verify-identity and validate-purchase are separate checks, and "
        "record-reason is only logged in some procedures. Use the procedures to decide which step a "
        "moment in the chat belongs to, and mark a step outside the usual list only with clear evidence.",
        "",
        "Procedures (steps agents logged for each intent):",
    ]
    for i in intents:
        if i.id not in procs:
            continue
        usual, some = procs[i.id]
        text = ", ".join(usual) if usual else "none"
        if some:
            text += f"; sometimes {', '.join(some)}"
        lines.append(f"  {i.id}: {text}")
    lines += ["", "What each step looks like (agent's last message, customer's reply, then the agent logged the step):"]
    for step, exs in examples.items():
        for intent, agent, customer in exs:
            reply = f' / Customer: "{_clip(customer)}"' if customer else ""
            lines.append(f'  {step} [{intent}]: Agent: "{_clip(agent)}"{reply}')
    return "\n".join(lines)


def build_system_prompt_with_cards(intents: list[Intent], calls: list[Call]) -> str:
    """The zero-shot prompt with the cards inserted before the rules."""
    base = build_system_prompt(intents)
    head, rules = base.split("\nRules:\n", 1)
    return f"{head}\n{build_cards(calls, intents)}\n\nRules:\n{rules}"
