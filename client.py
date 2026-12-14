"""API client for the Streamlit app.

All HTTP calls to the PolicyPal API are made here, along with the Streamlit caching for them.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import httpx
import streamlit as st
from dotenv import load_dotenv

_ENV_PATH = Path(__file__).resolve().parent / ".env"


class APIError(Exception):
    """Error raised when the PolicyPal FastAPI backend returns an error or is unreachable."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


def get_api_url() -> str:
    """Return the configured FastAPI backend base URL without a trailing slash."""
    load_dotenv(_ENV_PATH, override=False)
    return os.getenv("API_URL", "http://127.0.0.1:8000").strip().rstrip("/")


@st.cache_resource(show_spinner=False)
def get_http_client() -> httpx.Client:
    """Return a cached HTTP client shared across Streamlit reruns."""
    return httpx.Client(base_url=get_api_url(), timeout=60.0)


def _auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _extract_error_message(response: httpx.Response) -> str:
    """Extract a readable message from FastAPI JSON errors or plain text bodies."""
    try:
        data = response.json()
    except ValueError:
        text = response.text.strip()
        return text or f"HTTP {response.status_code}"

    if isinstance(data, dict) and "detail" in data:
        detail = data["detail"]
        if isinstance(detail, str):
            return detail
        if isinstance(detail, list) and detail:
            messages: list[str] = []
            for item in detail:
                if isinstance(item, dict) and "msg" in item:
                    msg = str(item["msg"])
                    if msg.lower().startswith("value error, "):
                        msg = msg[len("value error, ") :]
                    messages.append(msg)
                else:
                    messages.append(str(item))
            return "; ".join(messages)
        return str(detail)

    return str(data)


def _handle_response(response: httpx.Response) -> Any:
    if response.status_code >= 400:
        raise APIError(response.status_code, _extract_error_message(response))
    if response.status_code == 204 or not response.content:
        return None
    return response.json()


def _request(method: str, path: str, **kwargs: Any) -> Any:
    try:
        response = get_http_client().request(method, path, **kwargs)
    except httpx.RequestError as exc:
        raise APIError(
            0,
            f"Cannot reach PolicyPal API at {get_api_url()}. Make sure uvicorn is running. ({exc})",
        ) from exc
    return _handle_response(response)


def register(email: str, name: str, password: str) -> dict[str, Any]:
    """Create a new PolicyPal user account."""
    return _request(
        "POST",
        "/auth/register",
        json={"email": email, "name": name, "password": password},
    )


def login(email: str, password: str) -> dict[str, Any]:
    """Authenticate an existing user and return the bearer access token payload."""
    return _request(
        "POST",
        "/auth/login",
        json={"email": email, "password": password},
    )


@st.cache_data(ttl=60, show_spinner=False)
def get_me(token: str) -> dict[str, Any]:
    """Fetch the authenticated user's profile, cached for 60s per bearer token."""
    return _request("GET", "/auth/me", headers=_auth_headers(token))


@st.cache_data(ttl=60, show_spinner=False)
def get_documents(token: str) -> list[dict[str, Any]]:
    """Fetch the authenticated user's uploaded documents, cached for 60s per token."""
    return _request("GET", "/documents", headers=_auth_headers(token))


@st.cache_data(ttl=300, show_spinner=False)
def get_document_suggestions(token: str, document_id: int) -> list[str]:
    """Fetch up to 3 suggested questions for one document, cached per token and document."""
    data = _request(
        "GET",
        f"/documents/{document_id}/suggestions",
        headers=_auth_headers(token),
    )
    questions = data.get("questions", []) if isinstance(data, dict) else []
    return [str(q) for q in questions[:3]]


def clear_user_caches() -> None:
    """Invalidate cached user profile, document list, and suggestion entries."""
    get_me.clear()
    get_documents.clear()
    get_document_suggestions.clear()


def upload_document(
    token: str,
    filename: str,
    content: bytes,
    content_type: Optional[str] = None,
) -> dict[str, Any]:
    """Upload a .pdf or .docx document for the authenticated user and clear caches."""
    lower = filename.lower()
    if content_type:
        mime = content_type
    elif lower.endswith(".pdf"):
        mime = "application/pdf"
    elif lower.endswith(".docx"):
        mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    else:
        mime = "application/octet-stream"

    result = _request(
        "POST",
        "/documents",
        headers=_auth_headers(token),
        files={"file": (filename, content, mime)},
    )
    clear_user_caches()
    return result


def delete_document(token: str, document_id: int) -> None:
    """Delete one uploaded document owned by the authenticated user and clear caches."""
    _request("DELETE", f"/documents/{document_id}", headers=_auth_headers(token))
    clear_user_caches()


def send_chat(
    token: str,
    conversation_id: str,
    question: str,
    document_id: Optional[int] = None,
) -> dict[str, Any]:
    """Send a question to the authenticated RAG chat endpoint."""
    payload: dict[str, Any] = {
        "conversation_id": conversation_id,
        "question": question,
    }
    if document_id is not None:
        payload["document_id"] = document_id
    return _request(
        "POST",
        "/chat",
        headers=_auth_headers(token),
        json=payload,
    )


def get_chat_history(token: str, conversation_id: str) -> dict[str, Any]:
    """Fetch stored conversation turns for one authenticated conversation ID."""
    return _request(
        "GET",
        f"/chat/{conversation_id}/history",
        headers=_auth_headers(token),
    )


def delete_chat(token: str, conversation_id: str) -> None:
    """Delete an authenticated conversation's memory on the API server."""
    _request("DELETE", f"/chat/{conversation_id}", headers=_auth_headers(token))


def send_guest_chat(session_id: str, question: str) -> dict[str, Any]:
    """Send a visitor question (max 3 free turns per visitor session)."""
    return _request(
        "POST",
        "/chat/guest",
        json={"session_id": session_id, "question": question},
    )
