import json
import os

import pytest

from callqa.cli import main
from callqa.data import load_abcd
from callqa.evaluate import Scored, missing_required, paired_bootstrap, per_step, summarize
from callqa.scorers import BaselineScorer, LLMScorer, Prediction, build_user_prompt, parse_answer
from synthetic import make_abcd


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    return make_abcd(str(tmp_path_factory.mktemp("abcd")))


@pytest.fixture(scope="module")
def data(data_dir):
    return load_abcd(data_dir)


class FakeClient:
    """Answers like a model would, from a lookup of transcript -> reply text."""

    def __init__(self, answers: dict[str, str]):
        self.answers, self.calls = answers, 0

    def complete(self, system, user):
        self.calls += 1
        return self.answers[user], 1000, 50


def gold_answers(calls, wrap=True):
    out = {}
    for c in calls:
        body = json.dumps({"intent": c.intent, "steps": sorted(c.steps),
                           "evidence": {s: "quote" for s in c.steps}})
        out[build_user_prompt(c)] = f"Here you go:\n```json\n{body}\n```" if wrap else body
    return out


def test_loader_hides_the_system_log_and_maps_intents(data):
    assert {k: len(v) for k, v in data.calls.items()} == {"train": 80, "dev": 16, "test": 24}
    call = next(c for c in data.calls["test"] if c.intent == "recover_username")
    assert "pulled up" not in call.transcript().lower()  # system actions are not in the transcript
    assert call.actions == ("pull-up-account", "verify-identity")
    assert call.steps == {"pull-up-account", "verify-identity"}
    # FAQ variants fold into the official intents; untracked actions aren't steps
    assert {c.intent for c in data.calls["test"]} == {"recover_username", "recover_password", "pricing", "timing"}
    faq = next(c for c in data.calls["test"] if c.intent == "pricing")
    assert faq.actions == ("search-faq",) and faq.steps == frozenset()
    assert [i.name for i in data.intents] == ["Recover Username", "Recover Password", "Pricing FAQ", "Timing FAQ"]
    assert all(i.example for i in data.intents)


def test_missing_required_steps(data):
    pw = [c for c in data.calls["test"] if c.intent == "recover_password"]
    gaps = [missing_required(c.intent, c.steps, data.required_steps) for c in pw]
    assert gaps.count(frozenset({"make-password"})) == 2 and gaps.count(frozenset()) == 4
    assert missing_required("pricing", frozenset(), data.required_steps) == frozenset()  # no checklist for FAQs


def test_parse_answer_tolerates_real_model_output(data):
    ids = data.intent_ids
    ok = parse_answer('```json\n{"intent": "pricing", "steps": ["Pull-Up-Account", "nonsense"], '
                      '"evidence": {"pull-up-account": "let me look"}}\n```', ids, data.intents)
    assert ok == ("pricing", frozenset({"pull-up-account"}), {"pull-up-account": "let me look"}, "")
    by_name = parse_answer('{"intent": "Recover Password", "steps": "make-password"}', ids, data.intents)
    assert by_name[0] == "recover_password" and by_name[1] == {"make-password"}
    assert parse_answer('{"intent": "refund"}', ids, data.intents)[0] == "unknown"
    assert parse_answer("I can't tell.", ids, data.intents)[3] == "no JSON in answer"
    assert parse_answer('{"intent": ', ids, data.intents)[3] == "no JSON in answer"


def test_llm_scorer_caches_and_survives_failures(data, tmp_path):
    test = data.calls["test"]
    client = FakeClient(gold_answers(test))
    cache = str(tmp_path / "cache.jsonl")
    preds = LLMScorer(client, "fake", data.intents, cache_path=cache, workers=1).predict(test, progress=False)
    assert client.calls == len({build_user_prompt(c) for c in test})  # identical chats are asked once
    assert [p.intent for p in preds] == [c.intent for c in test]
    assert all(p.steps == c.steps for p, c in zip(preds, test))

    again = FakeClient({})  # would fail if asked anything
    preds2 = LLMScorer(again, "fake", data.intents, cache_path=cache).predict(test, progress=False)
    assert again.calls == 0 and [p.intent for p in preds2] == [p.intent for p in preds]

    class Broken:
        def complete(self, system, user):
            raise TimeoutError("API down")

    scorer = LLMScorer(Broken(), "broken", data.intents, retries=1)
    bad = scorer.predict(test[:2], progress=False)
    assert all(p.intent == "unknown" and "TimeoutError" in p.error for p in bad)


def test_metrics_match_hand_counts(data):
    calls = [c for c in data.calls["test"] if c.intent == "recover_username"][:2]
    preds = [
        Prediction(calls[0].call_id, "recover_username", frozenset({"pull-up-account", "verify-identity"})),
        Prediction(calls[1].call_id, "recover_password", frozenset({"pull-up-account", "send-link"})),
    ]
    s = Scored("t", calls, preds)
    m = summarize(s, data.required_steps)
    assert m["intent_accuracy"] == 0.5
    # truth: 2 steps per call. tp = 2 + 1, fp = 1 (send-link), fn = 1 (verify-identity)
    assert m["steps_precision"] == pytest.approx(3 / 4) and m["steps_recall"] == pytest.approx(3 / 4)
    assert m["steps_all_right"] == 0.5
    # call 2 looks like a password call missing make-password + enter-details: a false flag
    assert m["flagged_true"] == 0 and m["flagged_pred"] == 1 and m["scorecard_agreement"] == 0.5
    rows = {r["step"]: r for r in per_step(s)}
    assert rows["send-link"]["false_alarms"] == 1 and rows["verify-identity"]["missed"] == 1
    d = paired_bootstrap(s, s, data.required_steps, n_boot=50)
    assert all(v == (0.0, 0.0, 0.0) for v in d.values())


def test_baseline_learns_the_patterns(data):
    model = BaselineScorer().fit(data.calls["train"])
    s = Scored("baseline", data.calls["test"], model.predict(data.calls["test"]))
    m = summarize(s, data.required_steps)
    assert m["intent_accuracy"] == 1.0
    assert m["steps_micro_f1"] > 0.9


def test_cli_end_to_end(data_dir, data, tmp_path, capsys):
    out = str(tmp_path / "results")
    client = FakeClient(gold_answers(data.calls["test"], wrap=False))
    rc = main(["--data-dir", data_dir, "--out", out, "--n", "0", "--llm", "openai", "--model", "fake-model",
               "--price-in", "1", "--price-out", "5"], client=client)
    assert rc == 0
    report = open(os.path.join(out, "report_baseline_fake-model_n24.md"), encoding="utf-8").read()
    assert "| fake-model | 100.0% |" in report and "Is the difference real?" in report
    assert "per 1,000 calls" in report
    assert os.path.exists(os.path.join(out, "predictions_fake-model.csv"))
    assert os.path.exists(os.path.join(out, "cache", "fake-model.jsonl"))
    assert "fake-model" in capsys.readouterr().out


def test_cards_teach_procedures_from_few_calls(data):
    from callqa.cards import build_system_prompt_with_cards, exchange_before, procedures, sample_per_intent, step_examples
    from callqa.scorers import build_system_prompt

    few = sample_per_intent(data.calls["train"], 3, seed=0)
    assert len(few) == 12 and all(c.split == "train" for c in few)
    assert sorted(c.intent for c in few).count("recover_password") == 3

    call = next(c for c in data.calls["train"] if c.intent == "recover_username")
    pos = call.action_at[call.actions.index("verify-identity")]
    assert exchange_before(call, pos) == ("Thanks. I also need your zip code and order ID to verify you.",
                                          "12345 and order 999")

    procs = procedures(data.calls["train"])  # every 3rd password call skips make-password
    assert procs["recover_username"] == (["pull-up-account", "verify-identity"], [])
    assert procs["recover_password"] == (["pull-up-account", "enter-details", "make-password"], [])
    assert procs["pricing"] == ([], [])
    ex = step_examples(few)
    assert ex["verify-identity"][0][1].startswith("Thanks. I also need your zip code")
    assert ex["promo-code"] == []

    base = build_system_prompt(data.intents)
    with_cards = build_system_prompt_with_cards(data.intents, few)
    assert with_cards.startswith(base.split("\nRules:\n")[0]) and with_cards.endswith(base.split("\nRules:\n")[1])
    assert "  recover_password: pull-up-account, enter-details, make-password" in with_cards
    assert "from 12 reviewed chats" in with_cards


def test_cli_few_label_experiment(data_dir, data, tmp_path):
    out = str(tmp_path / "results")
    client = FakeClient(gold_answers(data.calls["test"]))
    assert main(["--data-dir", data_dir, "--out", out, "--n", "0", "--shots", "3", "--llm", "openai",
                 "--model", "m"], client=client) == 0
    report = open(os.path.join(out, "report_baseline_baseline-3shot_m_m_cards3_n24.md"), encoding="utf-8").read()
    for line in ("| m+cards3 vs m |", "| m+cards3 vs baseline-3shot |", "| m+cards3 vs baseline |", "| m vs baseline |"):
        assert line in report
    assert "use the same 12 labeled training calls" in report
    assert os.path.exists(os.path.join(out, "cache", "m_cards3_seed0.jsonl"))
    assert os.path.exists(os.path.join(out, "predictions_m+cards3.csv"))


def test_cli_warns_about_failed_requests(data_dir, data, tmp_path, capsys):
    class RateLimited:
        def complete(self, system, user):
            raise RuntimeError("RateLimitError: Error code: 429")

    main(["--data-dir", data_dir, "--out", str(tmp_path), "--n", "4", "--llm", "openai", "--model", "rl",
          "--retries", "1"], client=RateLimited())
    out = capsys.readouterr().out
    assert "WARNING: 4 rl requests failed (RuntimeError)" in out and "retry only those" in out
