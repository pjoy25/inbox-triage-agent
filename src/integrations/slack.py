"""
Slack digest poster.

Posts a single Block Kit message per run with sections for urgent + needs_reply.
We deliberately don't try to render every triaged email — the value is filtering
the inbox down to what actually needs the user's eyes.
"""

from __future__ import annotations

import logging
from typing import Any

import requests

log = logging.getLogger(__name__)


class SlackClient:
    def __init__(self, webhook_url: str):
        self._webhook = webhook_url

    def post_digest(
        self,
        urgent: list[dict[str, Any]],
        needs_reply: list[dict[str, Any]],
        archived_count: int,
        fyi_count: int,
    ) -> None:
        blocks: list[dict[str, Any]] = [
            {
                "type": "header",
                "text": {"type": "plain_text", "text": "Inbox triage"},
            },
            {
                "type": "context",
                "elements": [
                    {
                        "type": "mrkdwn",
                        "text": (
                            f"*{len(urgent)}* urgent · "
                            f"*{len(needs_reply)}* drafted · "
                            f"*{fyi_count}* FYI · "
                            f"*{archived_count}* archived"
                        ),
                    }
                ],
            },
            {"type": "divider"},
        ]

        if urgent:
            blocks.append(
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": ":rotating_light: *Urgent — needs your attention*",
                    },
                }
            )
            for item in urgent:
                blocks.append(
                    {
                        "type": "section",
                        "text": {
                            "type": "mrkdwn",
                            "text": (
                                f"*{_clean(item['subject'])}*\n"
                                f"_from {_clean(item['from'])}_\n"
                                f">{_clean(item['reasoning'])}"
                            ),
                        },
                    }
                )

        if needs_reply:
            blocks.append({"type": "divider"})
            blocks.append(
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": ":pencil2: *Drafts ready for review*",
                    },
                }
            )
            for item in needs_reply:
                preview = (item.get("draft_reply") or "")[:240]
                blocks.append(
                    {
                        "type": "section",
                        "text": {
                            "type": "mrkdwn",
                            "text": (
                                f"*{_clean(item['subject'])}*\n"
                                f"_from {_clean(item['from'])}_\n"
                                f"```{_clean(preview)}```"
                            ),
                        },
                    }
                )

        if not urgent and not needs_reply:
            blocks.append(
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": ":coffee: Inbox clear. Nothing needed your attention.",
                    },
                }
            )

        resp = requests.post(self._webhook, json={"blocks": blocks}, timeout=10)
        resp.raise_for_status()


def _clean(s: str) -> str:
    """Slack mrkdwn-safe escaping, keep it minimal."""
    return (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")[:500]
