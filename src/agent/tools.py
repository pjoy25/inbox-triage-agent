"""
Tool definitions for the triage agent.

Design notes:
- search_threads / get_thread_history exist so the agent can pull context
  before deciding. A reply that says "as discussed last Tuesday" is useless
  if you triage the email in isolation.
- find_similar_corrections lets the agent learn from past human edits
  *during* a single triage, not just via system-prompt few-shots. If the user
  has corrected 3 emails from this sender before, the agent should know.
- commit_triage is the only way the agent can finalize. This forces the
  loop to terminate explicitly with structured output rather than relying
  on the model to "stop talking" at the right moment.
"""

from __future__ import annotations

from typing import Any

from src.integrations.gmail import GmailClient
from src.learning.corrections import CorrectionsStore


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "search_threads",
        "description": (
            "Search the user's Gmail for prior threads matching a query. "
            "Use this to check if the current email is part of an ongoing "
            "conversation, references a past commitment, or duplicates an "
            "existing thread. Returns up to 5 thread summaries."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Gmail search query. Supports operators like "
                        "'from:', 'subject:', 'after:'. Example: "
                        "'from:acme.com invoice'."
                    ),
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_thread_history",
        "description": (
            "Fetch the full message history of a thread by ID. Use this when "
            "the email references a prior exchange and you need the actual "
            "content of those messages, not just summaries."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "thread_id": {"type": "string"},
            },
            "required": ["thread_id"],
        },
    },
    {
        "name": "find_similar_corrections",
        "description": (
            "Look up past human corrections that are similar to the current "
            "email. Returns examples of how the user actually wanted past "
            "drafts to look. Use this BEFORE drafting a reply if the sender "
            "or topic looks familiar."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sender": {"type": "string"},
                "topic_keywords": {
                    "type": "string",
                    "description": "2-5 keywords describing the email topic",
                },
            },
            "required": ["sender"],
        },
    },
    {
        "name": "commit_triage",
        "description": (
            "Commit the final triage decision. Call this exactly once, at "
            "the end, when you have enough context to categorize and (if "
            "needed) draft a reply. After this is called the loop ends."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "enum": ["urgent", "needs_reply", "fyi", "archive"],
                    "description": (
                        "urgent: needs human attention today, time-sensitive. "
                        "needs_reply: should be answered but not urgent — "
                        "draft a reply. "
                        "fyi: informational, no action needed. "
                        "archive: noise, newsletters, automated notifications."
                    ),
                },
                "confidence": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                    "description": "0-1, how confident in this categorization",
                },
                "reasoning": {
                    "type": "string",
                    "description": (
                        "1-2 sentences explaining the call. Reference any "
                        "context pulled from tools."
                    ),
                },
                "draft_reply": {
                    "type": "string",
                    "description": (
                        "Required when category is 'needs_reply'. Match the "
                        "user's voice from corrections examples. Omit "
                        "otherwise."
                    ),
                },
            },
            "required": ["category", "confidence", "reasoning"],
        },
    },
]


def dispatch_tool(
    name: str,
    args: dict[str, Any],
    gmail: GmailClient,
    corrections: CorrectionsStore,
) -> dict[str, Any]:
    """Route a tool call to the right backend."""
    if name == "search_threads":
        return {"threads": gmail.search_threads(args["query"], limit=5)}

    if name == "get_thread_history":
        return {"messages": gmail.get_thread(args["thread_id"])}

    if name == "find_similar_corrections":
        return {
            "examples": corrections.find_similar(
                sender=args["sender"],
                keywords=args.get("topic_keywords", ""),
                limit=3,
            )
        }

    return {"error": f"unknown tool: {name}"}
