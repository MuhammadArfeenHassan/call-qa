"""Scorers: read a transcript, say what the call was about and which steps the agent took.

Two kinds, with the same output so they can be compared on the same calls:

* :class:`BaselineScorer` - TF-IDF + logistic regression, trained on ABCD's 8,034 labeled
  training calls. Cheap and strong, but it needs labeled calls from the same company.
* :class:`LLMScorer` - one prompt per call to any chat model, with no training data:
  only the list of intents (one example request each) and a description of each step.
  This is the situation a new customer of a conversation-AI vendor is in.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .data import STEPS, Call, Intent


@dataclass
class Prediction:
    call_id: str
    intent: str
    steps: frozenset[str]
    evidence: dict[str, str] = field(default_factory=dict)  # step -> short quote (LLM only)
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    error: str = ""  # set if the model's answer couldn't be used


# --------------------------------------------------------------------------- baseline


class BaselineScorer:
    name = "baseline"

    def __init__(self, steps: list[str] | None = None, random_state: int = 0):
        self.step_names = list(steps or STEPS)
        self.random_state = random_state

    def fit(self, calls: list[Call]) -> "BaselineScorer":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        texts = [c.transcript() for c in calls]
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000)
        X = self.vec.fit_transform(texts)
        self.intent_model = LogisticRegression(C=10, max_iter=3000, random_state=self.random_state)
        self.intent_model.fit(X, [c.intent for c in calls])
        self.step_models = {}
        for s in self.step_names:
            y = [s in c.steps for c in calls]
            if any(y) and not all(y):
                m = LogisticRegression(C=4, max_iter=3000, random_state=self.random_state)
                self.step_models[s] = m.fit(X, y)
        return self

    def predict(self, calls: list[Call]) -> list[Prediction]:
        X = self.vec.transform([c.transcript() for c in calls])
        intents = self.intent_model.predict(X)
        done = {s: m.predict(X) for s, m in self.step_models.items()}
        return [
            Prediction(c.call_id, str(intents[i]), frozenset(s for s, p in done.items() if p[i]))
            for i, c in enumerate(calls)
        ]


# --------------------------------------------------------------------------- prompt


def build_system_prompt(intents: list[Intent], steps: dict[str, str] = STEPS) -> str:
    lines = [
        "You review customer-service chats for an online clothing store. For each chat, report "
        "what the customer contacted us about and which steps the agent completed.",
        "",
        "INTENTS (pick exactly one id). Format: id: name - example request",
    ]
    area = None
    for i in intents:
        if i.area != area:
            area = i.area
            lines.append(f"[{area}]")
        ex = f' - "{i.example}"' if i.example else ""
        lines.append(f"  {i.id}: {i.name}{ex}")
    lines += ["", "STEPS the agent may complete (list every one that happened, by id):"]
    lines += [f"  {sid}: {desc}" for sid, desc in steps.items()]
    lines += [
        "",
        "Rules:",
        "- The transcript is all you see. Agents act in other systems while chatting, so count a step "
        "when the chat shows the agent did it or clearly says they are doing it (e.g. 'I've issued a refund', "
        "'let me pull up your account'), and the customer gave what it needs.",
        "- Do not count a step the agent only offered, explained, or decided against.",
        "- For each step you list, quote the words that show it (12 words or fewer).",
        "",
        "Answer with only this JSON object:",
        '{"intent": "<intent id>", "steps": ["<step id>", ...], "evidence": {"<step id>": "<quote>"}}',
    ]
    return "\n".join(lines)


def build_user_prompt(call: Call) -> str:
    return f"Chat transcript:\n\n{call.transcript()}"


_JSON_RE = re.compile(r"\{.*\}", re.S)


def parse_answer(text: str, intent_ids: list[str], intents: list[Intent] | None = None) -> tuple[str, frozenset, dict, str]:
    """Pull (intent, steps, evidence, error) out of a model's reply, tolerating fences and chatter."""
    m = _JSON_RE.search(text or "")
    if not m:
        return "unknown", frozenset(), {}, "no JSON in answer"
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return "unknown", frozenset(), {}, "invalid JSON"
    if not isinstance(obj, dict):
        return "unknown", frozenset(), {}, "JSON is not an object"

    raw_intent = str(obj.get("intent", "")).strip()
    by_name = {i.name.lower(): i.id for i in (intents or [])}
    norm = raw_intent.lower().replace(" ", "_")
    if raw_intent in intent_ids:
        intent, err = raw_intent, ""
    elif norm in intent_ids:
        intent, err = norm, ""
    elif raw_intent.lower() in by_name:
        intent, err = by_name[raw_intent.lower()], ""
    else:
        intent, err = "unknown", f"intent not in the list: {raw_intent!r}"

    raw_steps = obj.get("steps") or []
    if isinstance(raw_steps, str):
        raw_steps = [raw_steps]
    steps = frozenset(str(s).strip().lower() for s in raw_steps if str(s).strip().lower() in STEPS)
    evidence = obj.get("evidence") or {}
    if not isinstance(evidence, dict):
        evidence = {}
    evidence = {str(k): str(v)[:200] for k, v in evidence.items() if str(k) in steps}
    return intent, steps, evidence, err


# --------------------------------------------------------------------------- model clients


class AnthropicClient:
    def __init__(self, model: str, max_tokens: int = 700):
        import anthropic

        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model, self.max_tokens = model, max_tokens

    def complete(self, system: str, user: str) -> tuple[str, int, int]:
        r = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            # The system prompt is the same for every call: let the API cache it.
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        u = r.usage
        tokens_in = (u.input_tokens or 0) + (getattr(u, "cache_read_input_tokens", 0) or 0) + (
            getattr(u, "cache_creation_input_tokens", 0) or 0
        )
        return text, tokens_in, u.output_tokens or 0


class OpenAICompatibleClient:
    """OpenAI, or anything with the same API: Gemini, Groq, Ollama, vLLM, Databricks serving."""

    def __init__(self, model: str, base_url: str | None = None, api_key_env: str = "OPENAI_API_KEY", max_tokens: int = 700):
        import openai

        key = os.environ.get(api_key_env) or ("ollama" if base_url and "localhost" in base_url else None)
        if not key:
            raise RuntimeError(f"Set the {api_key_env} environment variable to your API key.")
        self.client = openai.OpenAI(api_key=key, base_url=base_url)
        self.model, self.max_tokens = model, max_tokens
        self._legacy_params = True

    def complete(self, system: str, user: str) -> tuple[str, int, int]:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if self._legacy_params:
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=msgs, temperature=0, max_tokens=self.max_tokens
                )
            except Exception as exc:  # newer reasoning models reject temperature / max_tokens
                if "temperature" not in str(exc) and "max_tokens" not in str(exc):
                    raise
                self._legacy_params = False
        if not self._legacy_params:
            r = self.client.chat.completions.create(
                model=self.model, messages=msgs, max_completion_tokens=self.max_tokens * 4
            )
        u = r.usage
        return r.choices[0].message.content or "", getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0


# --------------------------------------------------------------------------- LLM scorer


class LLMScorer:
    """Scores calls with a chat model. Answers are cached on disk, so reruns cost nothing and
    an interrupted run picks up where it stopped."""

    def __init__(self, client, model_name: str, intents: list[Intent], cache_path: str | None = None,
                 workers: int = 4, retries: int = 6, system: str | None = None):
        self.client = client
        self.name = model_name
        self.intents = intents
        self.intent_ids = [i.id for i in intents]
        self.system = system or build_system_prompt(intents)
        self.workers, self.retries = workers, retries
        self.cache_path = cache_path
        self.cache: dict[str, dict] = {}
        self._lock = threading.Lock()
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self.cache[row["key"]] = row
        self.calls_made = 0

    def _key(self, user: str) -> str:
        return hashlib.sha256(f"{self.name}\n{self.system}\n{user}".encode()).hexdigest()

    def _ask(self, call: Call) -> dict:
        user = build_user_prompt(call)
        key = self._key(user)
        if key in self.cache:
            return self.cache[key]
        last_exc = None
        for attempt in range(self.retries):
            try:
                t0 = time.time()
                text, tin, tout = self.client.complete(self.system, user)
                row = {"key": key, "call_id": call.call_id, "text": text, "input_tokens": tin,
                       "output_tokens": tout, "seconds": round(time.time() - t0, 2)}
                break
            except Exception as exc:  # rate limits, timeouts: back off and retry
                last_exc = exc
                if attempt < self.retries - 1:
                    # 5, 10, 20, 40, 60 s: long enough for per-minute rate limits to reset
                    time.sleep(min(60, 5 * 2 ** attempt))
        else:
            return {"key": key, "call_id": call.call_id, "text": "", "error": f"{type(last_exc).__name__}: {last_exc}"}
        with self._lock:
            self.calls_made += 1
            self.cache[key] = row
            if self.cache_path:
                os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
                with open(self.cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
        return row

    def predict(self, calls: list[Call], progress: bool = True) -> list[Prediction]:
        rows: list[dict | None] = [None] * len(calls)
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = {pool.submit(self._ask, c): i for i, c in enumerate(calls)}
            for n, fut in enumerate(futures, 1):
                rows[futures[fut]] = fut.result()
                if progress and (n % 25 == 0 or n == len(calls)):
                    print(f"    {n}/{len(calls)} calls scored ({self.calls_made} new model calls)", flush=True)
        preds = []
        for c, row in zip(calls, rows):
            if row.get("error"):
                preds.append(Prediction(c.call_id, "unknown", frozenset(), error=row["error"]))
                continue
            intent, steps, evidence, err = parse_answer(row["text"], self.intent_ids, self.intents)
            preds.append(Prediction(c.call_id, intent, steps, evidence, row.get("input_tokens", 0),
                                    row.get("output_tokens", 0), row.get("seconds", 0.0), err))
        return preds
