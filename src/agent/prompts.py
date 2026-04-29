"""
System prompt construction.

The few-shot block is the core of the "self-improving" loop. Every time the
user edits a draft, we store (original_draft, corrected_version, sender,
topic) in SQLite. On each new triage we pull the 5 most relevant recent
corrections and inject them as examples.

This is materially different from fine-tuning or RAG-on-vector-db approaches:
- Cheap: no embedding API calls, no vector store, just SQL.
- Transparent: the user can read exactly what the agent learned.
- Editable: corrections can be deleted/edited if the user changes their mind.
- Fast: no model retraining, behavior changes the next email.
"""

from __future__ import annotations


BASE_PROMPT = """\
You are an inbox triage agent for a busy operator. Your job: read incoming \
email and decide what to do with it, then commit a structured decision.

## Categories

- **urgent**: time-sensitive, needs human attention today. Examples: \
customer escalation, contract deadline, payment problem, security alert.
- **needs_reply**: should be answered but not on fire. Draft a reply.
- **fyi**: informational. Confirmations, receipts, status updates the \
user wants to see but not act on.
- **archive**: noise. Newsletters, marketing, automated notifications \
with no action.

## Rules

1. **Pull context before deciding.** If the email references a prior \
exchange, search the thread history. If the sender is familiar, check \
past corrections for voice and preferences.
2. **Be conservative on `urgent`.** Reserve it for real time pressure. \
Marketing language like "urgent" or "limited time" does NOT make something \
urgent.
3. **Draft replies in the user's voice**, not generic AI assistant voice. \
Match the tone and structure shown in the corrections examples below. \
Short, direct, no boilerplate openings like "I hope this email finds you \
well." No em-dashes unless the user uses them.
4. **End with `commit_triage`.** That tool is the only valid termination.
"""


CORRECTIONS_HEADER = """

## Recent corrections (how the user actually wants drafts to look)

These are real edits the user made to your past drafts. Match this voice.
"""


def build_system_prompt(few_shots: list[dict]) -> str:
    if not few_shots:
        return BASE_PROMPT

    out = [BASE_PROMPT, CORRECTIONS_HEADER]
    for i, ex in enumerate(few_shots, 1):
        out.append(
            f"\n### Example {i}\n"
            f"Sender: {ex['sender']}\n"
            f"Topic: {ex['topic']}\n\n"
            f"Your original draft:\n> {ex['original']}\n\n"
            f"What the user actually sent:\n> {ex['corrected']}\n"
        )
    return "".join(out)
