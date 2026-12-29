"""Tiny ABCD-format files, so tests run without downloading the real data."""

from __future__ import annotations

import gzip
import json
import os
import random

ONTOLOGY = {"intents": {"subflows": {
    "account_access": ["recover_username", "recover_password"],
    "storewide_query": ["pricing", "timing"],
}}}
GUIDELINES = {
    "Account Access": {"subflows": {"Recover Username": {"note": "customer’s “username”"}, "Recover Password": {}}},
    "Storewide Query": {"subflows": {"Pricing FAQ": {}, "Timing FAQ": {}}},
}
KB = {
    "recover_username": ["pull-up-account", "verify-identity"],
    "recover_password": ["pull-up-account", "enter-details", "make-password"],
}

# (flow, raw subflow, opening request, [(speaker, text, action)])
TEMPLATES = [
    ("account_access", "recover_username", "I forgot my username and cannot get into my account at all",
     [("agent", "May I have your full name please?", None), ("customer", "{name}", None),
      ("action", "Account has been pulled up for {name}.", "pull-up-account"),
      ("agent", "Thanks. I also need your zip code and order ID to verify you.", None),
      ("customer", "12345 and order 999", None),
      ("action", "Identity verification in progress ...", "verify-identity"),
      ("agent", "Your username is {name}123.", None)]),
    ("account_access", "recover_password", "I forgot my password and need a new one to log in please",
     [("agent", "Sure, what is your name?", None), ("customer", "{name}", None),
      ("action", "Account has been pulled up for {name}.", "pull-up-account"),
      ("agent", "Please give me your email so I can enter it.", None), ("customer", "x@y.com", None),
      ("action", "Details of x@y.com have been entered.", "enter-details"),
      ("action", "A password has been generated.", "make-password"),
      ("agent", "I have generated a new password for you.", None)]),
    ("storewide_query", "pricing_2", "how much does overnight shipping cost on your store today",
     [("action", "Searching the FAQ pages ...", "search-faq"),
      ("agent", "Overnight shipping costs $20.", None)]),
    ("storewide_query", "timing_1", "when can I use a promo code that I just received by email",
     [("action", "Searching the FAQ pages ...", "search-faq"),
      ("agent", "Promo codes work right away.", None)]),
]
NAMES = ["ana lee", "bo chen", "cy park", "di ross", "ed kim", "fay wu"]


def _convo(cid: int, template, rng: random.Random, skip_last_action: bool = False) -> dict:
    flow, subflow, opening, script = template
    name = rng.choice(NAMES)
    original, delexed = [["agent", "Hi, how can I help?"], ["customer", opening]], []
    actions = [i for i, t in enumerate(script) if t[0] == "action"]
    for i, (speaker, text, action) in enumerate(script):
        if skip_last_action and actions and i == actions[-1]:
            continue
        original.append([speaker, text.format(name=name)])
    for speaker, text in original:
        action = next((a for s, t, a in script if s == "action" and t.format(name=name) == text), None)
        delexed.append({"speaker": speaker, "text": text.lower(),
                        "targets": [subflow, "take_action" if action else None, action, [], -1]})
    return {"convo_id": cid, "scenario": {"flow": flow, "subflow": subflow}, "original": original, "delexed": delexed}


def make_abcd(data_dir: str, per_intent: dict | None = None, seed: int = 0) -> str:
    per_intent = per_intent or {"train": 20, "dev": 4, "test": 6}
    rng = random.Random(seed)
    os.makedirs(data_dir, exist_ok=True)
    out, cid = {}, 1
    for split, n in per_intent.items():
        convos = []
        for t in TEMPLATES:
            for k in range(n):
                # every 3rd password call skips make-password: a "required step missing" case
                convos.append(_convo(cid, t, rng, skip_last_action=(t[1] == "recover_password" and k % 3 == 0)))
                cid += 1
        out[split] = convos
    with gzip.open(os.path.join(data_dir, "abcd_v1.1.json.gz"), "wt", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    for name, obj in (("ontology.json", ONTOLOGY), ("guidelines.json", GUIDELINES), ("kb.json", KB)):
        with open(os.path.join(data_dir, name), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
    return data_dir
