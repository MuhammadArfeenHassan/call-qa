# Call QA: scoring support conversations against what agents actually did

![tests](https://github.com/MuhammadArfeenHassan/call-qa/actions/workflows/tests.yml/badge.svg)

Conversation-intelligence tools read customer-service transcripts and fill in a QA scorecard:
what the customer wanted, and whether the agent verified identity, issued the refund,
escalated when they should have. This project measures how well that works, using the one
thing most transcript datasets don't have: **a log of what the agent really did in the
company's systems**.

It uses ASAPP's public [ABCD dataset](https://github.com/asappresearch/abcd): 10,042
support chats for an online clothing store, each with the customer's intent (55 kinds) and
the agent's system actions. Scorers see only the conversation. The log is kept back as
the answer key.

- **Two scorers, same calls**: a TF-IDF + logistic regression baseline trained on 8,034
  labeled chats, and any LLM (Claude, OpenAI, Gemini, or a local model through Ollama)
  with no training data, only a description of each intent and step
- **Three measures**: intent, each of 16 agent steps (precision and recall against the
  log), and agreement with the scorecard a QA team would build
- **Differences tested**: paired bootstrap over calls, so a gap between scorers comes with
  a 95% interval
- **Auditable LLM answers**: the model quotes the words behind every step it reports
- **Cheap to rerun**: LLM answers are cached on disk, so reruns cost nothing and an
  interrupted run picks up where it stopped. Rate-limited requests are retried with waits
  of up to a minute; calls that still fail are retried on the next run
- **Tested**: 10 tests on small synthetic chats in ABCD's format (with a fake model), run
  by GitHub Actions on every push

## Results

The same 300 random test chats for both scorers. The baseline is trained on 8,034 labeled
chats; Gemini 3.5 Flash-Lite gets no training data, only the intent list and step descriptions.

| Scorer | Intent accuracy | Steps precision | Steps recall | Steps F1 | All steps right | Scorecard agrees |
|---|---|---|---|---|---|---|
| Baseline (TF-IDF + logistic regression) | 90.3% | 91.5% | 87.4% | 89.4% | 64.0% | 88.0% |
| Gemini 3.5 Flash-Lite, no training data | 84.7% | 77.1% | 74.8% | 76.0% | 36.7% | 77.3% |
| **Difference (95% interval)** | **-5.7 pts [-9.3, -2.0]** | | | **-13.4 pts [-16.0, -10.8]** | | **-10.7 pts [-16.0, -5.7]** |

On all 1,004 test chats the baseline scores 91.5% intent accuracy and 90.0% steps F1.
Gemini used about 2,400 input tokens and 70 output tokens per chat, at 1.4 s per chat
(Gemini API free tier).

Reports: [`results/report_baseline_gemini-3.5-flash-lite_n300.md`](results/report_baseline_gemini-3.5-flash-lite_n300.md)
(per-step tables for both scorers) and [`results/report_baseline_n1004.md`](results/report_baseline_n1004.md).

**In one line:** with no labeled calls, an LLM gets about 85% of intents and three-quarters
of agent steps right on day one. 8,000 labeled calls are worth another 6 points on intent and
13 on steps, and the reasons for the LLM's gap are specific (finding 3).

## Findings

**1. A literal checklist flags half of all calls.** The guide lists the steps each intent
calls for. By the system log, 494 of 1,004 test chats (49%) skip at least one of them. But
the guide lists every branch of the procedure, not one path. The 8 most common gap
patterns cover 97 of those calls; reading one example of each, 7 were the agent doing the
right thing:

- The search bar worked again after the customer logged out and back in, so the later
  troubleshooting steps weren't needed.
- A bronze member asking about a refund has to wait the full 7 days, so nothing is updated.
- The system said the "missing" subscription was still active, so nothing needed reinstating.

Only 1 was a real deviation: the agent used a different identity check than the guide asks
for. A scorecard that just ticks boxes would bury the real misses under false flags. It
needs the procedure's branches (if the purchase is over 90 days old, no refund), which is
where an LLM reading the guide could help.

**2. Agents announce checks but not changes.** Steps the customer takes part in are
easy to spot: the baseline finds pulling up the account (98% recall on all 1,004 chats),
validating a purchase (96%) and asking the customer to log out and in (98%). Changes the agent
makes in the background are harder: placing an order for the customer (57%), changing the
account (71%), issuing a refund (71%). In the chat these often show up only as "all done!".
The LLM, which reads for meaning rather than familiar phrasing, catches more of them on the
300-chat sample (refund 82% vs 73%, account change 83% vs 70%, sending a link 90% vs 68%;
each from about 20 chats, so treat these as directional). But both miss a third of orders
placed for the customer. For the steps that cost money, the transcript alone can't confirm
what happened. QA needs the system log too.

**3. The LLM's mistakes are about the company's systems, not the conversation.** Its biggest
losses are on steps that mean the same thing to the customer but are separate actions in the
store's tools:

- *Verify identity* vs *validate purchase*: 23 of its 42 false "verified identity" calls were
  purchase validations (username, email and order ID instead of name, account and zip). The
  customer is proving who they are either way; the agent uses a different screen.
- *Record reason* (36% precision, 39% recall): it marks a reason whenever the customer gives
  one ("they weigh a TON and make my calves sore"), but agents only log a reason in some
  procedures, and sometimes they log it as *enter details* instead.

Where a step has a clear real-world meaning (a promo code, a new password, a link) Gemini is
as good as the trained model or better. The gap comes from house conventions a model can't
know from one description. That points to the fix: a handful of labeled calls per procedure
in the prompt, or the trained model for convention-heavy steps and the LLM for the rest.
It also matters for the scorecard: Gemini flags 204 of 300 calls as missing a step, against
152 by the log, so 3 in 10 of its flags are false (the baseline: 1 in 10).

**4. The hardest intents differ by one fact.** The baseline's most common mix-ups are pairs
like *promo code invalid* vs *promo code out of date*, and *due date* vs *due amount* of a
subscription bill. The customer often says the same words for both. The difference only
shows up later in the chat, or only in the store's systems.

## Experiment: what a few labeled calls buy

Finding 3 says the LLM lacks the store's conventions, which live in labeled calls. A new
customer of a conversation-AI vendor doesn't have 8,000 of them, but can label a few. So:
take **3 labeled calls per intent** (165 calls, 2% of the training set) and use them two ways.

- **Baseline-3shot**: the same TF-IDF model, trained on only those 165 calls.
- **LLM + procedure cards**: the 165 calls compressed into the prompt (about 2,500 extra
  tokens, instead of ~90,000 for the calls themselves). For each intent, the steps agents
  usually log; for each step, two real exchanges just before an agent logged it, e.g.
  `validate-purchase: Agent: "May I have your username, email address, and the order ID?"`.
  Built by [`src/callqa/cards.py`](src/callqa/cards.py) from training calls only.

Same 300 test chats:

| Scorer | Labeled calls used | Intent accuracy | Steps F1 | Scorecard agrees |
|---|---|---|---|---|
| Baseline | 8,034 | 90.3% | 89.4% | 88.0% |
| Baseline-3shot | 165 | 66.3% | 55.6% | 67.7% |
| Gemini 3.5 Flash-Lite, zero-shot | 0 | 84.7% | 76.0% | 77.3% |
| Gemini 3.5 Flash-Lite + cards | 165 | | | |

<!-- TODO: fill the cards row and the comparison from results/report_*cards3*.md -->

With few labels, the trained model collapses (66% intent, 56% steps F1) and the zero-shot
LLM is far ahead of it.

Run it: `python scripts/evaluate.py --shots 3 --llm ...` (same LLM options as below). Zero-shot
answers come from the cache if you've run that model before.

## How it works

```
ABCD chat ──> transcript (agent + customer turns)  ──> scorer ──> intent + steps + quotes
         └──> system log (hidden from the scorer)  ──────────────> answer key
```

1. **Data** (`src/callqa/data.py`): loads ABCD, removes the system actions from each
   transcript and keeps them as ground truth. ABCD's finer FAQ labels are folded into its
   official 55 intents. Each intent gets one example request from the training split (the
   one closest to that intent's average wording) for the LLM prompt.
2. **Scorers** (`src/callqa/scorers.py`): the baseline, and an LLM scorer that sends one
   prompt per chat (about 2,700 tokens) and gets back JSON: intent, steps, and a quote per step.
3. **Evaluation** (`src/callqa/evaluate.py`): accuracy and macro-F1 for intent; precision,
   recall and F1 per step; scorecard agreement; paired bootstrap between scorers; the most
   confused intents; a Markdown report and a CSV of every prediction.

The 16 tracked steps are the agent actions a reviewer cares about. Internal lookups (FAQ
search, the "oracle" that checks a claim) are left out: the customer never hears about them.

## Run it

```bash
pip install -r requirements.txt
python scripts/download_data.py          # ABCD, about 42 MB, into data/
python scripts/evaluate.py --n 0         # baseline on all 1,004 test chats, about 30 s
```

With an LLM (scores a random 300 test chats by default; `--n 0` for all):

```bash
pip install -r requirements-llm.txt

# Claude
export ANTHROPIC_API_KEY=...
python scripts/evaluate.py --llm anthropic --model claude-haiku-5-5

# OpenAI
export OPENAI_API_KEY=...
python scripts/evaluate.py --llm openai --model <model name>

# Gemini (has a free tier), through its OpenAI-compatible endpoint
export GEMINI_API_KEY=...
python scripts/evaluate.py --llm openai --model <Gemini model name> \
    --base-url https://generativelanguage.googleapis.com/v1beta/openai/ --api-key-env GEMINI_API_KEY

# A local model with Ollama, no key, no cost
python scripts/evaluate.py --llm openai --model llama3.1 --base-url http://localhost:11434/v1
```

On Windows PowerShell, set the key with `$env:ANTHROPIC_API_KEY="..."`. `--price-in` and
`--price-out` (USD per million tokens, from the provider's pricing page) add a cost line to the report. With Claude, the shared
system prompt is cached, so the real bill is lower than that line.

Add `--shots 3` to also run the few-label experiment above (`--shots 5` for 5 calls per intent).

Outputs in `results/`: `report_<scorers>_n<calls>.md`, `predictions_<scorer>.csv` (every
call, with missed and false-alarm steps and the model's quotes), and `cache/`.

Tests: `pip install -r requirements-dev.txt` then `python -m pytest`.

## Design decisions

- **The system log as ground truth.** Human QA scores disagree with each other. The log
  records what happened, so step recall means something exact.
- **The LLM gets no training data.** A new customer of a conversation-AI vendor has no
  labeled calls. The baseline shows what 8,000 labeled calls buy; the LLM shows what you
  get on day one.
- **Same calls, paired comparison.** LLM runs cost money, so they use a sample. The
  baseline is scored on the exact same sample, and the bootstrap resamples calls for both
  at once.
- **Quotes for every step.** A QA lead won't trust a checkbox they can't check. The quotes
  also make the errors easy to read in the predictions CSV.
- **Bad answers are counted, not dropped.** If the model's reply isn't valid JSON or names
  an intent that doesn't exist, the call counts as wrong and the report says how often.

## Project layout

```
src/callqa/data.py        load ABCD, split transcript from system log, intents and steps
src/callqa/scorers.py     baseline, prompt, answer parsing, Claude / OpenAI-compatible clients, cache
src/callqa/cards.py       procedure cards: a few labeled calls compressed into the prompt
src/callqa/evaluate.py    metrics, scorecard, paired bootstrap, report
src/callqa/cli.py         the evaluate command
scripts/                  download_data.py, evaluate.py
tests/                    synthetic ABCD-format chats and tests (fake model, no API key)
results/                  reports (predictions and cache are not committed)
```

## Data

ABCD: Derek Chen, Howard Chen, Yi Yang, Alexander Lin, Zhou Yu. *Action-Based Conversations
Dataset: A Corpus for Building More In-Depth Task-Oriented Dialogue Systems.* NAACL 2021.
MIT license. The data is downloaded from the authors' repository, not stored here.
