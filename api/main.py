"""The PolicyPal API. Start it from the project folder with:

    uvicorn api.main:app --port 8000

The API owns PostgreSQL, the vector store, the RAG pipeline and Langfuse tracing.
Models, the vector store client and the compiled graphs are built once and reused across requests.
"""

import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import psycopg
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Response, UploadFile, status
from rag.ingest import ALLOWED_EXTENSIONS, ingest_file
from rag.rag_graph import (
    ask_document,
    ask_guest,
    ask_normal,
    clear_suggestions,
    delete_history,
    get_history,
    suggest_questions,
)
from rag.store import delete_collection

from api.db import get_conn
from api.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentResponse,
    GuestChatRequest,
    GuestChatResponse,
    HistoryResponse,
    LoginRequest,
    RegisterRequest,
    SourceItem,
    SuggestionsResponse,
    TokenResponse,
    TurnItem,
    UserResponse,
)
from api.security import create_token, get_current_user, hash_password, verify_password

load_dotenv(override=True)

app = FastAPI(title="PolicyPal API")

GUEST_FREE_LIMIT = 3
_GUEST_LOCK = threading.Lock()
_GUEST_COUNTS: Dict[str, int] = {}


def _get_upload_dir() -> Path:
    path = Path(os.environ.get("UPLOAD_DIR", "./uploads")).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _format_timestamp(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post(
    "/auth/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED
)
def register(payload: RegisterRequest, conn: psycopg.Connection = Depends(get_conn)):
    existing = conn.execute(
        "SELECT 1 FROM user_table WHERE LOWER(user_email) = LOWER(%s)",
        (payload.email,),
    ).fetchone()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this e-mail address already exists.",
        )

    pw_hash = hash_password(payload.password)
    try:
        row = conn.execute(
            """
            INSERT INTO user_table (user_email, user_name, password_hash)
            VALUES (%s, %s, %s)
            RETURNING user_id, user_email, user_name
            """,
            (payload.email, payload.name, pw_hash),
        ).fetchone()
    except psycopg.errors.UniqueViolation as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this e-mail address already exists.",
        ) from exc

    return UserResponse(user_id=row[0], email=row[1], name=row[2])


@app.post("/auth/login", response_model=TokenResponse)
def login(payload: LoginRequest, conn: psycopg.Connection = Depends(get_conn)):
    row = conn.execute(
        "SELECT user_id, password_hash FROM user_table WHERE LOWER(user_email) = LOWER(%s)",
        (payload.email,),
    ).fetchone()

    # Use the exact same error message for unknown e-mail and wrong password
    if row is None or not verify_password(payload.password, row[1]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid e-mail or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = create_token(row[0])
    return TokenResponse(access_token=token, token_type="bearer")


@app.get("/auth/me", response_model=UserResponse)
def auth_me(current_user: Dict[str, Any] = Depends(get_current_user)):
    return UserResponse(
        user_id=current_user["user_id"],
        email=current_user["email"],
        name=current_user["name"],
    )


@app.post(
    "/documents", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED
)
async def upload_document(
    file: UploadFile = File(...),
    current_user: Dict[str, Any] = Depends(get_current_user),
    conn: psycopg.Connection = Depends(get_conn),
):
    filename = Path(file.filename or "").name.strip()
    if not filename:
        raise HTTPException(
            status_code=422,
            detail="Uploaded file must have a filename.",
        )

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=422,
            detail="Unsupported file type. Only PDF (.pdf) and Word (.docx) files are allowed.",
        )

    data = await file.read()
    if not data:
        raise HTTPException(
            status_code=422,
            detail=f"Uploaded file '{filename}' is empty.",
        )

    user_id = current_user["user_id"]
    user_dir = _get_upload_dir() / f"user_{user_id}"
    user_dir.mkdir(parents=True, exist_ok=True)
    target_path = user_dir / filename
    target_path.write_bytes(data)

    try:
        col_name, chunk_count = ingest_file(user_id, target_path, filename)
    except ValueError as exc:
        target_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    clear_suggestions(col_name)

    row = conn.execute(
        """
        INSERT INTO documents (user_id, filename, collection_name, chunks, uploaded_at)
        VALUES (%s, %s, %s, %s, NOW())
        ON CONFLICT (user_id, filename)
        DO UPDATE SET
            collection_name = EXCLUDED.collection_name,
            chunks = EXCLUDED.chunks,
            uploaded_at = NOW()
        RETURNING document_id, filename, chunks, uploaded_at
        """,
        (user_id, filename, col_name, chunk_count),
    ).fetchone()

    return DocumentResponse(
        document_id=row[0],
        filename=row[1],
        chunks=row[2],
        uploaded_at=_format_timestamp(row[3]),
    )


@app.get("/documents", response_model=List[DocumentResponse])
def list_documents(
    current_user: Dict[str, Any] = Depends(get_current_user),
    conn: psycopg.Connection = Depends(get_conn),
):
    rows = conn.execute(
        """
        SELECT document_id, filename, chunks, uploaded_at
        FROM documents
        WHERE user_id = %s
        ORDER BY filename ASC
        """,
        (current_user["user_id"],),
    ).fetchall()

    return [
        DocumentResponse(
            document_id=r[0],
            filename=r[1],
            chunks=r[2],
            uploaded_at=_format_timestamp(r[3]),
        )
        for r in rows
    ]


@app.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: int,
    current_user: Dict[str, Any] = Depends(get_current_user),
    conn: psycopg.Connection = Depends(get_conn),
):
    user_id = current_user["user_id"]
    row = conn.execute(
        "SELECT filename, collection_name FROM documents WHERE document_id = %s AND user_id = %s",
        (document_id, user_id),
    ).fetchone()

    # Return 404 both when document doesn't exist and when owned by someone else
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    filename, col_name = row[0], row[1]
    delete_collection(col_name)
    clear_suggestions(col_name)

    file_path = _get_upload_dir() / f"user_{user_id}" / filename
    file_path.unlink(missing_ok=True)

    conn.execute(
        "DELETE FROM documents WHERE document_id = %s AND user_id = %s",
        (document_id, user_id),
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get("/documents/{document_id}/suggestions", response_model=SuggestionsResponse)
def get_document_suggestions(
    document_id: int,
    current_user: Dict[str, Any] = Depends(get_current_user),
    conn: psycopg.Connection = Depends(get_conn),
):
    user_id = current_user["user_id"]
    row = conn.execute(
        "SELECT filename, collection_name FROM documents WHERE document_id = %s AND user_id = %s",
        (document_id, user_id),
    ).fetchone()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    return SuggestionsResponse(questions=suggest_questions(row[1], row[0]))


@app.post("/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
    conn: psycopg.Connection = Depends(get_conn),
):
    user_id = current_user["user_id"]

    if payload.document_id is not None:
        row = conn.execute(
            "SELECT collection_name FROM documents WHERE document_id = %s AND user_id = %s",
            (payload.document_id, user_id),
        ).fetchone()
        if row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found.",
            )
        result = ask_document(
            user_id, payload.conversation_id, row[0], payload.question
        )
    else:
        result = ask_normal(user_id, payload.conversation_id, payload.question)

    return ChatResponse(
        answer=result["answer"],
        found=result["found"],
        sources=[SourceItem(**s) for s in result["sources"]],
        turns_in_memory=result["turns_in_memory"],
    )


@app.get("/chat/{conversation_id}/history", response_model=HistoryResponse)
def chat_history(
    conversation_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    turns = get_history(current_user["user_id"], conversation_id)
    return HistoryResponse(
        turns=[TurnItem(**t) for t in turns],
        count=len(turns),
    )


@app.delete("/chat/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_chat(
    conversation_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    delete_history(current_user["user_id"], conversation_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.post("/chat/guest", response_model=GuestChatResponse)
def guest_chat(payload: GuestChatRequest):
    with _GUEST_LOCK:
        used = _GUEST_COUNTS.get(payload.session_id, 0)
        if used >= GUEST_FREE_LIMIT:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Free question limit reached. Please log in or create an account to continue.",
            )
        _GUEST_COUNTS[payload.session_id] = used + 1
        free_left = GUEST_FREE_LIMIT - (used + 1)

    try:
        answer = ask_guest(payload.session_id, payload.question)
    except Exception:
        with _GUEST_LOCK:
            _GUEST_COUNTS[payload.session_id] = max(
                0, _GUEST_COUNTS.get(payload.session_id, 1) - 1
            )
        raise

    return GuestChatResponse(answer=answer, free_left=free_left)
