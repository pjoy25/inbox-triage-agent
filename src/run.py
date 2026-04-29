"""
Entry point. Run as a cron job (e.g. every 30 min during work hours) or on demand.

  python -m src.run                   # triage unread, post digest, exit
  python -m src.run --record-correction <email_id>  # interactive correction
  python -m src.run --stats           # print last-7-day stats
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from anthropic import Anthropic
from dotenv import load_dotenv

from src.agent.loop import TriageAgent
from src.integrations.gmail import GmailClient
from src.integrations.slack import SlackClient
from src.learning.corrections import CorrectionsStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)
log = logging.getLogger("triage")


def run_triage(dry_run: bool = False) -> None:
    anthropic = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    gmail = GmailClient()
    slack = SlackClient(os.environ["SLACK_WEBHOOK_URL"])
    corrections = CorrectionsStore()
    agent = TriageAgent(anthropic, gmail, corrections)

    unread = gmail.list_unread(max_results=25)
    log.info("triaging %d unread emails", len(unread))

    urgent: list[dict] = []
    needs_reply: list[dict] = []
    fyi_count = 0
    archived_count = 0

    for email in unread:
        try:
            result = agent.triage(email)
        except Exception:
            log.exception("triage failed for %s", email["id"])
            continue

        log.info(
            "  %s -> %s (conf=%.2f, turns=%d, tools=%s)",
            email["subject"][:60],
            result.category,
            result.confidence,
            result.turns,
            result.tools_used,
        )

        corrections.log_triage(
            email_id=result.email_id,
            category=result.category,
            confidence=result.confidence,
            turns=result.turns,
            tools_used=result.tools_used,
        )

        record = {
            "subject": email["subject"],
            "from": email["from"],
            "reasoning": result.reasoning,
            "draft_reply": result.draft_reply,
            "thread_id": email["thread_id"],
        }

        if result.category == "urgent":
            urgent.append(record)
            if not dry_run:
                gmail.apply_label(email["id"], "Triage/Urgent")

        elif result.category == "needs_reply":
            needs_reply.append(record)
            if not dry_run and result.draft_reply:
                gmail.create_draft(
                    thread_id=email["thread_id"],
                    to=email["from"],
                    subject=f"Re: {email['subject']}",
                    body=result.draft_reply,
                )
                gmail.apply_label(email["id"], "Triage/Needs-Reply")

        elif result.category == "fyi":
            fyi_count += 1
            if not dry_run:
                gmail.apply_label(email["id"], "Triage/FYI")

        else:  # archive
            archived_count += 1
            if not dry_run:
                gmail.apply_label(email["id"], "Triage/Archive")

    if not dry_run:
        slack.post_digest(urgent, needs_reply, archived_count, fyi_count)

    log.info(
        "done: %d urgent, %d drafted, %d FYI, %d archived",
        len(urgent), len(needs_reply), fyi_count, archived_count,
    )


def show_stats() -> None:
    store = CorrectionsStore()
    stats = store.stats(days=7)
    print("Last 7 days:")
    for cat, row in stats.items():
        print(f"  {cat:15} count={row['n']:3} avg_confidence={row['avg_conf']:.2f} avg_turns={row['avg_turns']:.1f}")


def record_correction_interactive(email_id: str) -> None:
    """Capture a (original, corrected) pair from the user for learning."""
    store = CorrectionsStore()
    print(f"Recording correction for email {email_id}")
    sender = input("Sender (e.g. alice@acme.com): ").strip()
    topic = input("Topic (a few words): ").strip()
    print("Paste original draft, end with EOF (Ctrl-D):")
    original = sys.stdin.read().strip()
    print("\nPaste corrected version, end with EOF (Ctrl-D):")
    corrected = sys.stdin.read().strip()
    store.record_correction(sender, topic, original, corrected)
    print("Saved. Will be used as a few-shot example on the next run.")


def main():
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true", help="don't apply labels, post digest, or create drafts")
    p.add_argument("--stats", action="store_true")
    p.add_argument("--record-correction", metavar="EMAIL_ID")
    args = p.parse_args()

    if args.stats:
        show_stats()
    elif args.record_correction:
        record_correction_interactive(args.record_correction)
    else:
        run_triage(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
