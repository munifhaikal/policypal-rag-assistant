"""Pydantic models for API requests and responses."""
from typing import List, Optional

from pydantic import BaseModel, field_validator


class RegisterRequest(BaseModel):
    email: str
    name: str
    password: str

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        cleaned = value.strip()
        local, sep, domain = cleaned.partition("@")
        if not cleaned or sep != "@" or not local or not domain or "." not in domain:
            raise ValueError("Please provide a valid e-mail address.")
        if any(ch.isspace() for ch in cleaned):
            raise ValueError("E-mail address cannot contain spaces.")
        return cleaned

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Name cannot be empty.")
        return cleaned

    @field_validator("password")
    @classmethod
    def validate_password(cls, value: str) -> str:
        if len(value) < 8:
            raise ValueError("Password must be at least 8 characters long.")
        if len(value) > 64:
            raise ValueError("Password must be at most 64 characters long.")
        return value


class LoginRequest(BaseModel):
    email: str
    password: str

    @field_validator("email")
    @classmethod
    def validate_email_not_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("E-mail cannot be empty.")
        return cleaned

    @field_validator("password")
    @classmethod
    def validate_password_not_empty(cls, value: str) -> str:
        if not value:
            raise ValueError("Password cannot be empty.")
        return value


class UserResponse(BaseModel):
    user_id: int
    email: str
    name: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class DocumentResponse(BaseModel):
    document_id: int
    filename: str
    chunks: int
    uploaded_at: str


class SuggestionsResponse(BaseModel):
    questions: List[str]


class ChatRequest(BaseModel):
    conversation_id: str
    question: str
    document_id: Optional[int] = None

    @field_validator("conversation_id")
    @classmethod
    def validate_conversation_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("conversation_id cannot be empty.")
        return cleaned

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty.")
        return cleaned


class SourceItem(BaseModel):
    source: str
    location: str
    text: str


class ChatResponse(BaseModel):
    answer: str
    found: bool
    sources: List[SourceItem]
    turns_in_memory: int


class TurnItem(BaseModel):
    question: str
    answer: str


class HistoryResponse(BaseModel):
    turns: List[TurnItem]
    count: int


class GuestChatRequest(BaseModel):
    session_id: str
    question: str

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("session_id cannot be empty.")
        return cleaned

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty.")
        return cleaned


class GuestChatResponse(BaseModel):
    answer: str
    free_left: int
