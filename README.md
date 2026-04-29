# Inbox Triage Agent

A Python agent that reads a Gmail inbox, classifies each email (urgent / needs reply / FYI / archive), drafts replies in your voice for the ones that need answering, and posts a Slack digest of what actually deserves your attention.

It runs on cron. After a week of corrections it stops feeling like a generic AI assistant and starts sounding like you.

## Why this isn't another "AI inbox" wrapper

Most "AI inbox" tools pipe the email body into a single prompt and ask for a category. That works on toy emails and falls apart on real ones — a quote request that references a prior thread, a vendor follow-up that needs context from last month, a customer complaint that's a duplicate of an open ticket.

This one runs an **agent loop with tool use**. Claude decides when it needs more context — searching prior threads, pulling thread history, looking up similar past corrections — and only commits to a category and draft once it has enough information. Same way a human assistant actually triages.

Three things that distinguish it:

1. **Tool-use agent loop, not one-shot classification.** The model can call `search_threads`, `get_thread_history`, and `find_similar_corrections` mid-decision. Most triages finish in 2–4 turns. A hard cap at 8 turns prevents runaway loops.

2. **Self-improving via correction capture.** Every time you edit a draft before sending, the (original, corrected) pair gets stored in SQLite. On the next run, the 5 most relevant corrections are injected as few-shot examples in the system prompt. The agent can also pull targeted corrections mid-loop via tool call. No fine-tuning, no vector store, no embedding API calls — just SQL. Behavior changes the next email.

3. **Append-only, never destructive.** The agent applies labels and creates drafts. It never deletes, archives, or sends. You stay in the loop on every irreversible action.

## Architecture

```
┌──────────────┐     ┌─────────────────┐     ┌──────────────┐
│  Cron / CLI  │────▶│  TriageAgent    │◀───▶│  Anthropic   │
└──────────────┘     │  (loop.py)      │     │  (tool use)  │
                     └────────┬────────┘     └──────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
       ┌────────────┐  ┌────────────┐  ┌────────────┐
       │   Gmail    │  │ Corrections│  │   Slack    │
       │  (read +   │  │  (SQLite,  │  │  (digest)  │
       │   label)   │  │   learning)│  │            │
       └────────────┘  └────────────┘  └────────────┘
```

The agent's tool surface is intentionally small — `search_threads`, `get_thread_history`, `find_similar_corrections`, `commit_triage`. Smaller tool surfaces yield better agent decisions than kitchen-sink wrappers.

## Setup

```bash
git clone <this-repo>
cd inbox-triage-agent
pip install -r requirements.txt
```

Create `.env`:

```
ANTHROPIC_API_KEY=sk-ant-...
SLACK_WEBHOOK_URL=https://hooks.slack.com/services/...
```

Drop your Gmail OAuth client secrets at `config/credentials.json` ([how to get them](https://developers.google.com/gmail/api/quickstart/python)). First run will open a browser for the OAuth consent flow and write `config/token.json`.

## Usage

```bash
# Triage unread inbox, label, draft, post Slack digest
python -m src.run

# Same but skip all writes — useful for verifying behavior
python -m src.run --dry-run

# After editing a draft, capture the correction so the agent learns your voice
python -m src.run --record-correction <email_id>

# See category distribution + agent metrics for the last week
python -m src.run --stats
```

Set up cron for every 30 minutes during work hours:

```cron
*/30 9-18 * * 1-5 cd /path/to/inbox-triage-agent && python -m src.run >> log 2>&1
```

## Tests

```bash
python -m pytest tests/ -v
```

The tests mock Anthropic + Gmail and exercise the full agent loop: simple single-turn archive, multi-turn with thread lookup, corrections injection into system prompt, max-turns safety net, and similarity ranking. No API keys needed.

## File map

```
src/
├── agent/
│   ├── loop.py        # the tool-use loop
│   ├── tools.py       # tool definitions + dispatch
│   └── prompts.py     # system prompt + few-shot injection
├── integrations/
│   ├── gmail.py       # narrow Gmail wrapper, read + label only
│   └── slack.py       # digest formatter
├── learning/
│   └── corrections.py # SQLite-backed correction store
└── run.py             # CLI entry point
```

## Cost

Roughly $0.02 per email triaged at typical inbox volume (median 2-3 turns × ~1.5K input tokens × Sonnet pricing). A 500-email day costs about $10. Most days are well under that.

## License

MIT
