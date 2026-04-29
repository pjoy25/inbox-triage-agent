"""
Thin Gmail client wrapping the official google-api-python-client.

We expose only the methods the agent actually needs. No general-purpose
Gmail wrapper here — agents do better when their tool surface is small
and intention-revealing.
"""

from __future__ import annotations

import base64
import logging
from email.mime.text import MIMEText
from typing import Any

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

log = logging.getLogger(__name__)

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.modify",  # for labels, not delete
]


class GmailClient:
    def __init__(self, token_path: str = "config/token.json", creds_path: str = "config/credentials.json"):
        self._token_path = token_path
        self._creds_path = creds_path
        self._service = self._build_service()

    def _build_service(self):
        creds = None
        try:
            creds = Credentials.from_authorized_user_file(self._token_path, SCOPES)
        except FileNotFoundError:
            pass

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(self._creds_path, SCOPES)
                creds = flow.run_local_server(port=0)
            with open(self._token_path, "w") as f:
                f.write(creds.to_json())

        return build("gmail", "v1", credentials=creds)

    # -- read paths used by the runner ---------------------------------------

    def list_unread(self, max_results: int = 25) -> list[dict[str, Any]]:
        """Return unread inbox messages, newest first, with full bodies."""
        resp = (
            self._service.users()
            .messages()
            .list(userId="me", q="is:unread in:inbox", maxResults=max_results)
            .execute()
        )
        ids = [m["id"] for m in resp.get("messages", [])]
        return [self._fetch_message(mid) for mid in ids]

    def _fetch_message(self, message_id: str) -> dict[str, Any]:
        msg = (
            self._service.users()
            .messages()
            .get(userId="me", id=message_id, format="full")
            .execute()
        )
        headers = {h["name"].lower(): h["value"] for h in msg["payload"].get("headers", [])}
        return {
            "id": msg["id"],
            "thread_id": msg["threadId"],
            "from": headers.get("from", ""),
            "subject": headers.get("subject", ""),
            "date": headers.get("date", ""),
            "body": _extract_body(msg["payload"]),
        }

    # -- agent-facing tool implementations -----------------------------------

    def search_threads(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        resp = (
            self._service.users()
            .threads()
            .list(userId="me", q=query, maxResults=limit)
            .execute()
        )
        threads = []
        for t in resp.get("threads", []):
            threads.append(
                {
                    "thread_id": t["id"],
                    "snippet": t.get("snippet", ""),
                    "history_id": t.get("historyId"),
                }
            )
        return threads

    def get_thread(self, thread_id: str) -> list[dict[str, Any]]:
        thread = (
            self._service.users()
            .threads()
            .get(userId="me", id=thread_id, format="full")
            .execute()
        )
        out = []
        for msg in thread.get("messages", []):
            headers = {h["name"].lower(): h["value"] for h in msg["payload"].get("headers", [])}
            out.append(
                {
                    "from": headers.get("from", ""),
                    "date": headers.get("date", ""),
                    "subject": headers.get("subject", ""),
                    "body": _extract_body(msg["payload"])[:2000],
                }
            )
        return out

    # -- write paths (label only, never delete) ------------------------------

    def apply_label(self, message_id: str, label: str) -> None:
        label_id = self._ensure_label(label)
        self._service.users().messages().modify(
            userId="me",
            id=message_id,
            body={"addLabelIds": [label_id], "removeLabelIds": ["UNREAD"]},
        ).execute()

    def create_draft(self, thread_id: str, to: str, subject: str, body: str) -> str:
        message = MIMEText(body)
        message["to"] = to
        message["subject"] = subject
        raw = base64.urlsafe_b64encode(message.as_bytes()).decode()
        draft = (
            self._service.users()
            .drafts()
            .create(
                userId="me",
                body={"message": {"raw": raw, "threadId": thread_id}},
            )
            .execute()
        )
        return draft["id"]

    def _ensure_label(self, name: str) -> str:
        labels = self._service.users().labels().list(userId="me").execute().get("labels", [])
        for lab in labels:
            if lab["name"] == name:
                return lab["id"]
        created = (
            self._service.users()
            .labels()
            .create(
                userId="me",
                body={
                    "name": name,
                    "labelListVisibility": "labelShow",
                    "messageListVisibility": "show",
                },
            )
            .execute()
        )
        return created["id"]


def _extract_body(payload: dict[str, Any]) -> str:
    """Walk MIME parts and return the first text/plain we find, falling back to text/html."""
    if payload.get("mimeType") == "text/plain":
        data = payload.get("body", {}).get("data", "")
        return _b64(data)

    parts = payload.get("parts", [])
    plain = next((p for p in parts if p.get("mimeType") == "text/plain"), None)
    if plain:
        return _b64(plain.get("body", {}).get("data", ""))

    html = next((p for p in parts if p.get("mimeType") == "text/html"), None)
    if html:
        # Strip tags crudely; HTML emails are usually quoted-printable garbage anyway
        import re
        raw = _b64(html.get("body", {}).get("data", ""))
        return re.sub(r"<[^>]+>", " ", raw)

    # Recurse for multipart
    for p in parts:
        if p.get("parts"):
            result = _extract_body(p)
            if result:
                return result
    return ""


def _b64(data: str) -> str:
    if not data:
        return ""
    try:
        return base64.urlsafe_b64decode(data).decode("utf-8", errors="replace")
    except Exception:
        return ""
