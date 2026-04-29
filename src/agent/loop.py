"""
Agent loop using Claude's tool use API.

This is intentionally NOT a one-shot classifier. Most "AI inbox" projects pipe
the email body into a prompt and ask for a category. That works for trivial
cases and falls apart on anything real — a quote request that references a
prior thread, a vendor follow-up that needs context from last month, a
customer complaint that's actually a duplicate of an open ticket.

Instead, the agent runs a tool-use loop. Claude decides when it needs more
context (search prior threads, pull thread history, check the corrections
log) and only commits to a category + draft once it has enough information.
This mirrors how a human assistant actually triages email.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from anthropic import Anthropic

from src.agent.tools import TOOL_DEFINITIONS, dispatch_tool
from src.agent.prompts import build_system_prompt
from src.integrations.gmail import GmailClient
from src.learning.corrections import CorrectionsStore

log = logging.getLogger(__name__)

MODEL = "claude-sonnet-4-5"  # tool use + good reasoning, cheap enough for inbox volume
MAX_TURNS = 8  # hard cap; almost all triages finish in 2-4 turns


@dataclass
class TriageResult:
    email_id: str
    category: str  # urgent | needs_reply | fyi | archive
    confidence: float
    reasoning: str
    draft_reply: str | None
    tools_used: list[str]
    turns: int


class TriageAgent:
    def __init__(
        self,
        anthropic: Anthropic,
        gmail: GmailClient,
        corrections: CorrectionsStore,
    ):
        self.anthropic = anthropic
        self.gmail = gmail
        self.corrections = corrections

    def triage(self, email: dict[str, Any]) -> TriageResult:
        """
        Run the agent loop on a single email until it returns a final
        decision via the `commit_triage` tool, or hits the turn cap.
        """
        # Few-shot examples from past corrections — this is the "self-improving"
        # piece. When the user fixes a draft, that correction gets injected
        # into the next run's prompt so the agent learns user voice over time.
        few_shots = self.corrections.recent_examples(limit=5)
        system_prompt = build_system_prompt(few_shots)

        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": (
                    f"Triage this email.\n\n"
                    f"From: {email['from']}\n"
                    f"Subject: {email['subject']}\n"
                    f"Date: {email['date']}\n"
                    f"Thread ID: {email['thread_id']}\n\n"
                    f"---\n{email['body']}\n---"
                ),
            }
        ]

        tools_used: list[str] = []
        final: dict[str, Any] | None = None

        for turn in range(MAX_TURNS):
            response = self.anthropic.messages.create(
                model=MODEL,
                max_tokens=2048,
                system=system_prompt,
                tools=TOOL_DEFINITIONS,
                messages=messages,
            )

            # Append the model's full response to the conversation so tool
            # results land in the right place
            messages.append({"role": "assistant", "content": response.content})

            tool_uses = [b for b in response.content if b.type == "tool_use"]
            if not tool_uses:
                # Model stopped without committing — treat as low confidence FYI
                log.warning("agent stopped without commit on email %s", email["id"])
                final = {
                    "category": "fyi",
                    "confidence": 0.3,
                    "reasoning": "Agent did not reach a confident decision.",
                    "draft_reply": None,
                }
                break

            tool_results = []
            for tu in tool_uses:
                tools_used.append(tu.name)

                if tu.name == "commit_triage":
                    final = tu.input  # type: ignore[assignment]
                    break

                result = dispatch_tool(
                    name=tu.name,
                    args=tu.input,
                    gmail=self.gmail,
                    corrections=self.corrections,
                )
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu.id,
                        "content": json.dumps(result)[:8000],  # cap to avoid runaway
                    }
                )

            if final is not None:
                break

            messages.append({"role": "user", "content": tool_results})

        if final is None:
            final = {
                "category": "fyi",
                "confidence": 0.2,
                "reasoning": f"Hit max turns ({MAX_TURNS}) without commit.",
                "draft_reply": None,
            }

        return TriageResult(
            email_id=email["id"],
            category=final["category"],
            confidence=float(final.get("confidence", 0.5)),
            reasoning=final.get("reasoning", ""),
            draft_reply=final.get("draft_reply"),
            tools_used=tools_used,
            turns=turn + 1,
        )
