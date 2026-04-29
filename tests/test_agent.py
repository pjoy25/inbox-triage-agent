"""
Tests for the agent loop. Mocks Anthropic + Gmail so the loop logic itself
can be exercised without API keys. This is the test you actually want to ship —
it proves the tool-use plumbing works, the corrections store integrates, and
the runner handles each category correctly.
"""

from __future__ import annotations

import os
import tempfile
from unittest.mock import MagicMock

import pytest

from src.agent.loop import TriageAgent
from src.learning.corrections import CorrectionsStore


class FakeContent:
    def __init__(self, type_, **kwargs):
        self.type = type_
        for k, v in kwargs.items():
            setattr(self, k, v)


class FakeAnthropicResponse:
    def __init__(self, content):
        self.content = content


def _tool_use(name, input_, id_="t1"):
    return FakeContent("tool_use", id=id_, name=name, input=input_)


@pytest.fixture
def store():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    s = CorrectionsStore(db_path=path)
    yield s
    os.unlink(path)


@pytest.fixture
def fake_gmail():
    g = MagicMock()
    g.search_threads.return_value = []
    g.get_thread.return_value = []
    return g


def test_simple_archive_path(store, fake_gmail):
    """A clear newsletter should resolve in 1 turn with category=archive."""
    anthropic = MagicMock()
    anthropic.messages.create.return_value = FakeAnthropicResponse(
        content=[
            _tool_use(
                "commit_triage",
                {
                    "category": "archive",
                    "confidence": 0.95,
                    "reasoning": "Marketing newsletter from a list.",
                },
            )
        ]
    )

    agent = TriageAgent(anthropic, fake_gmail, store)
    result = agent.triage(
        {
            "id": "m1",
            "thread_id": "t1",
            "from": "newsletter@vendor.com",
            "subject": "Our weekly digest",
            "date": "2026-01-15",
            "body": "Read our latest articles!",
        }
    )

    assert result.category == "archive"
    assert result.confidence == 0.95
    assert result.turns == 1
    assert result.tools_used == ["commit_triage"]


def test_multi_turn_with_thread_lookup(store, fake_gmail):
    """
    Agent should be able to: search threads, fetch one, then commit.
    This proves the multi-turn loop works.
    """
    fake_gmail.search_threads.return_value = [
        {"thread_id": "abc", "snippet": "Earlier discussion about pricing"}
    ]
    fake_gmail.get_thread.return_value = [
        {"from": "alice@acme.com", "subject": "Re: pricing", "body": "Send me Q4 numbers", "date": "..."}
    ]

    anthropic = MagicMock()
    anthropic.messages.create.side_effect = [
        FakeAnthropicResponse(content=[_tool_use("search_threads", {"query": "from:alice@acme.com"})]),
        FakeAnthropicResponse(content=[_tool_use("get_thread_history", {"thread_id": "abc"})]),
        FakeAnthropicResponse(
            content=[
                _tool_use(
                    "commit_triage",
                    {
                        "category": "needs_reply",
                        "confidence": 0.8,
                        "reasoning": "Continuation of pricing thread; user asked for Q4 numbers.",
                        "draft_reply": "Hey Alice, Q4 numbers attached — let me know if you need a different cut.",
                    },
                )
            ]
        ),
    ]

    agent = TriageAgent(anthropic, fake_gmail, store)
    result = agent.triage(
        {
            "id": "m2",
            "thread_id": "abc",
            "from": "alice@acme.com",
            "subject": "Re: pricing",
            "date": "2026-01-15",
            "body": "Just following up on the numbers.",
        }
    )

    assert result.category == "needs_reply"
    assert result.draft_reply is not None
    assert result.turns == 3
    assert "search_threads" in result.tools_used
    assert "get_thread_history" in result.tools_used


def test_corrections_inject_as_few_shots(store, fake_gmail):
    """When a correction exists, it should appear in the system prompt."""
    store.record_correction(
        sender="alice@acme.com",
        topic="invoice",
        original="Dear Alice, I hope this finds you well. Please find...",
        corrected="hey — invoice attached, ping me if anything looks off",
    )

    anthropic = MagicMock()
    anthropic.messages.create.return_value = FakeAnthropicResponse(
        content=[_tool_use("commit_triage", {"category": "fyi", "confidence": 0.7, "reasoning": "ok"})]
    )

    agent = TriageAgent(anthropic, fake_gmail, store)
    agent.triage(
        {
            "id": "m3",
            "thread_id": "t",
            "from": "alice@acme.com",
            "subject": "ok",
            "date": "...",
            "body": "...",
        }
    )

    # Inspect the system prompt that was actually sent
    sent = anthropic.messages.create.call_args.kwargs
    assert "ping me if anything looks off" in sent["system"]
    assert "## Recent corrections" in sent["system"]


def test_max_turns_safety_net(store, fake_gmail):
    """If the model loops on tool calls without ever committing, we cap and degrade gracefully."""
    anthropic = MagicMock()
    anthropic.messages.create.return_value = FakeAnthropicResponse(
        content=[_tool_use("search_threads", {"query": "anything"})]
    )

    agent = TriageAgent(anthropic, fake_gmail, store)
    result = agent.triage(
        {"id": "m4", "thread_id": "t", "from": "x", "subject": "x", "date": "x", "body": "x"}
    )

    assert result.category == "fyi"
    assert result.confidence < 0.5
    assert "max turns" in result.reasoning.lower()


def test_corrections_find_similar_by_sender_domain(store):
    store.record_correction("alice@acme.com", "invoice Q3", "old", "fixed Q3")
    store.record_correction("bob@other.com", "shipping", "old", "fixed")
    store.record_correction("carol@acme.com", "invoice Q4", "old", "fixed Q4")

    results = store.find_similar(sender="dave@acme.com", keywords="invoice Q4")

    assert len(results) == 2  # both acme.com hits
    # The Q4 one should rank first because of keyword match
    assert "Q4" in results[0]["topic"]
