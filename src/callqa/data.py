"""Load ASAPP's ABCD dataset into calls a QA reviewer would see.

ABCD (Action-Based Conversations Dataset, Chen et al., NAACL 2021) has 10,042 customer-service
chats. Each one has the customer's intent and, alongside the chat, a log of every action the
agent took in the company's systems (verify identity, offer a refund, notify a manager...).

A QA reviewer only gets the conversation. So each :class:`Call` keeps the customer and agent
turns as the transcript, and moves the system actions into ``actions``: the ground truth for
"what did the agent actually do", which the scorers never see.
"""

from __future__ import annotations

import gzip
import json
import os
import urllib.request
from dataclasses import dataclass, field

ABCD_URL = "https://raw.githubusercontent.com/asappresearch/abcd/master/data/"
FILES = ("abcd_v1.1.json.gz", "ontology.json", "guidelines.json", "kb.json")

# Agent actions a reviewer cares about, with the plain-English meaning given to the model.
# Internal lookups (search-faq, ask-the-oracle, shipping-status...) are left out: they are
# tool use the customer never hears about, not steps of the procedure.
STEPS: dict[str, str] = {
    "pull-up-account": "Pulled up the customer's account (usually after asking for their full name or account ID)",
    "verify-identity": "Verified identity by checking at least 3 of: full name, account ID, order ID, zip code",
    "validate-purchase": "Validated the purchase by checking the username, email address and order ID",
    "membership": "Checked the customer's membership level (gold, silver, bronze, guest) to decide what they qualify for",
    "record-reason": "Recorded the reason or choice behind the request (e.g. why they return an item, the refund method, the current payment method or address)",
    "enter-details": "Entered other details into the system (e.g. email, phone number, address, PIN or security answer, or a note for an escalation)",
    "offer-refund": "Issued a refund for a specific dollar amount",
    "update-order": "Changed an order (shipping address or method, items, payment, a return, a removed fee, or a cancellation)",
    "update-account": "Changed the customer's account or subscription (e.g. reinstated a service, extended or paid a subscription, changed address or name)",
    "make-password": "Generated a new password for the customer",
    "send-link": "Sent the customer a link (e.g. to reset two-factor authentication or to look something up themselves)",
    "promo-code": "Gave the customer a promo code",
    "make-purchase": "Placed an order for the customer",
    "notify-team": "Escalated to a manager or another team who will follow up with the customer",
    "log-out-in": "Asked the customer to log out and log back in",
    "try-again": "Asked the customer to try again (e.g. re-enter the details, refresh the page)",
}

# A few intents in the data are finer-grained than ABCD's official 55; fold them back.
_INTENT_FIXES = {
    ("subscription_inquiry", "status_questions"): "status_active",
    ("order_issue", "status_delivery_date"): "status_delivery_time",
}


@dataclass(frozen=True)
class Intent:
    id: str  # e.g. "return_size"
    flow: str  # e.g. "product_defect"
    name: str  # e.g. "Return Due to Size"
    area: str  # e.g. "Product Defect"
    example: str = ""  # one customer request from the training split


@dataclass(frozen=True)
class Call:
    call_id: str
    split: str
    flow: str
    intent: str
    turns: tuple[tuple[str, str], ...]  # (speaker, text), speaker in {"agent", "customer"}
    actions: tuple[str, ...] = field(default=())  # system log, in order (hidden from scorers)
    action_at: tuple[int, ...] = field(default=())  # for each action, how many chat turns came before it

    @property
    def steps(self) -> frozenset[str]:
        """Tracked steps the agent really took, from the system log."""
        return frozenset(a for a in self.actions if a in STEPS)

    def transcript(self) -> str:
        return "\n".join(f"{'Agent' if s == 'agent' else 'Customer'}: {t.strip()}" for s, t in self.turns)


@dataclass
class ABCD:
    calls: dict[str, list[Call]]  # split -> calls
    intents: list[Intent]
    required_steps: dict[str, list[str]]  # intent -> steps the guide asks for (tracked steps only)

    @property
    def intent_ids(self) -> list[str]:
        return [i.id for i in self.intents]


def download(data_dir: str = "data") -> None:
    os.makedirs(data_dir, exist_ok=True)
    for name in FILES:
        path = os.path.join(data_dir, name)
        if os.path.exists(path):
            print(f"  have {name}")
            continue
        print(f"  downloading {name} ...")
        urllib.request.urlretrieve(ABCD_URL + name, path)


def _canonical_intent(flow: str, subflow: str, known: dict[str, str]) -> str:
    if subflow in known:
        return subflow
    if (flow, subflow) in _INTENT_FIXES:
        return _INTENT_FIXES[(flow, subflow)]
    # FAQ variants: "pricing_3" -> "pricing", "boots_how_2" -> "boots"
    head = subflow.split("_")[0]
    if known.get(head) == flow:
        return head
    raise ValueError(f"Unknown intent {flow}/{subflow}")


def _area_key(name: str) -> str:
    return name.lower().replace("-", "_").replace(" ", "_")


def load_abcd(data_dir: str = "data") -> ABCD:
    with open(os.path.join(data_dir, "ontology.json"), encoding="utf-8") as f:
        ontology = json.load(f)["intents"]["subflows"]
    with open(os.path.join(data_dir, "guidelines.json"), encoding="utf-8") as f:
        guidelines = json.load(f)
    with open(os.path.join(data_dir, "kb.json"), encoding="utf-8") as f:
        kb = json.load(f)
    with gzip.open(os.path.join(data_dir, "abcd_v1.1.json.gz"), "rt", encoding="utf-8") as f:
        raw = json.load(f)

    # Display names come from the guidelines, listed in the same order as the ontology.
    display = {_area_key(area): (area, list(v["subflows"])) for area, v in guidelines.items()}
    known = {s: flow for flow, subs in ontology.items() for s in subs}

    calls: dict[str, list[Call]] = {}
    for split, convos in raw.items():
        out = []
        for c in convos:
            flow = c["scenario"]["flow"]
            turns, actions, action_at = [], [], []
            if len(c["original"]) != len(c["delexed"]):
                raise ValueError(f"convo {c['convo_id']}: original and delexed turns differ in length")
            for orig, dlx in zip(c["original"], c["delexed"]):
                speaker, text = orig
                if speaker == "action":
                    actions.append(dlx["targets"][2])
                    action_at.append(len(turns))
                else:
                    turns.append((speaker, text))
            out.append(
                Call(
                    call_id=str(c["convo_id"]),
                    split=split,
                    flow=flow,
                    intent=_canonical_intent(flow, c["scenario"]["subflow"], known),
                    turns=tuple(turns),
                    actions=tuple(actions),
                    action_at=tuple(action_at),
                )
            )
        calls[split] = sorted(out, key=lambda x: int(x.call_id))

    examples = _pick_examples(calls.get("train", []))
    intents = []
    for flow, subs in ontology.items():
        area, names = display[flow]
        for sub, name in zip(subs, names):
            intents.append(Intent(sub, flow, name, area, examples.get(sub, "")))

    required = {i: [s for s in kb.get(i, []) if s in STEPS] for i in known}
    return ABCD(calls=calls, intents=intents, required_steps=required)


def opening_request(call: Call, min_words: int = 8) -> str | None:
    """The customer's first substantial message (usually what they want), if any."""
    for speaker, text in call.turns[:6]:
        if speaker == "customer" and len(text.split()) >= min_words:
            return text.strip()
    return None


def _pick_examples(train: list[Call]) -> dict[str, str]:
    """One typical opening request per intent: the one closest to that intent's average wording."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    pairs = [(c.intent, r) for c in train if (r := opening_request(c)) and len(r.split()) <= 40]
    if not pairs:
        return {}
    labels = np.array([p[0] for p in pairs])
    X = TfidfVectorizer(sublinear_tf=True).fit_transform([p[1] for p in pairs])
    out = {}
    for intent in sorted(set(labels)):
        idx = np.flatnonzero(labels == intent)
        centroid = np.asarray(X[idx].mean(axis=0))
        sims = X[idx] @ centroid.T
        out[intent] = pairs[idx[int(np.argmax(sims))]][1]
    return out
