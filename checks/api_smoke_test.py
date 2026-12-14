"""Smoke test for the API. Run it with the API running:  python checks/api_smoke_test.py [--no-models] [--full]"""
import os
import sys
import uuid
from pathlib import Path

import httpx
import psycopg
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent.parent
load_dotenv(HERE / ".env")
BASE = os.environ.get("API_URL", "http://127.0.0.1:8000")
SAMPLES = HERE / "sample_documents"
NO_MODELS, FULL = "--no-models" in sys.argv, "--full" in sys.argv
failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f"  ({str(detail)[:160]})"))


def bearer(r: httpx.Response) -> dict:
    return {"Authorization": f"Bearer {r.json().get('access_token', '') if r.status_code == 200 else ''}"}


def upload(client, headers, name, mime):
    return client.post("/documents", headers=headers, files={"file": (name, (SAMPLES / name).read_bytes(), mime)}, timeout=120)


def main() -> int:
    run = uuid.uuid4().hex[:8]
    a_mail, b_mail, password = f"anna.{run}@example.test", f"ben.{run}@example.test", "Correct-horse-9"
    client = httpx.Client(base_url=BASE, timeout=60)

    print("Start-up")
    r = client.get("/health")
    check("GET /health -> 200 {status: ok}", r.status_code == 200 and r.json() == {"status": "ok"}, r.text)

    print("Registering")
    r = client.post("/auth/register", json={"email": a_mail, "name": "Anna Tan", "password": password})
    body = r.json() if r.status_code == 201 else {}
    check("register -> 201 with user_id, email, name", r.status_code == 201 and {"user_id", "email", "name"} <= set(body), r.text)
    check("the answer never contains the password or its hash", "password" not in r.text.lower(), r.text)
    r = client.post("/auth/register", json={"email": a_mail.upper(), "name": "Other Anna", "password": password})
    check("same e-mail in capital letters -> 409", r.status_code == 409, f"{r.status_code} {r.text}")
    r = client.post("/auth/register", json={"email": f"x.{run}@example.test", "name": "Short", "password": "short"})
    check("password shorter than 8 -> 422", r.status_code == 422, f"{r.status_code} {r.text}")
    r = client.post("/auth/register", json={"email": "not-an-email", "name": "Bad Mail", "password": password})
    check("e-mail without @ -> 422", r.status_code == 422, f"{r.status_code} {r.text}")
    r = client.post("/auth/register", json={"email": f"y.{run}@example.test", "name": "   ", "password": password})
    check("empty name -> 422", r.status_code == 422, f"{r.status_code} {r.text}")
    r = client.post("/auth/register", json={"email": b_mail, "name": "Ben Lee", "password": password})
    check("second user registers -> 201", r.status_code == 201, r.text)

    print("Passwords are stored hashed")
    try:
        with psycopg.connect(host=os.environ["DB_HOST"], port=os.environ["DB_PORT"], dbname=os.environ["DB_NAME"],
                             user=os.environ["DB_USER"], password=os.environ["DB_PASSWORD"]) as conn:
            row = conn.execute("SELECT password_hash FROM user_table WHERE lower(user_email) = lower(%s)", (a_mail,)).fetchone()
        stored = row[0] if row else ""
        check("password_hash is not the password and looks like a real hash", bool(stored) and stored != password and password not in stored and len(stored) >= 40, stored[:20])
    except Exception as exc:  # the table or the column names differ from schema.sql, or the settings are wrong
        check("user_table with columns user_email and password_hash can be read", False, exc)

    print("Logging in")
    r = client.post("/auth/login", json={"email": a_mail, "password": "wrong-password"})
    check("wrong password -> 401", r.status_code == 401, f"{r.status_code} {r.text}")
    r = client.post("/auth/login", json={"email": f"nobody.{run}@example.test", "password": password})
    check("unknown e-mail -> 401", r.status_code == 401, f"{r.status_code} {r.text}")
    r = client.post("/auth/login", json={"email": a_mail.upper(), "password": password})
    check("login (e-mail in capitals) -> 200 with access_token and token_type bearer", r.status_code == 200 and r.json().get("token_type") == "bearer" and r.json().get("access_token"), r.text)
    tok_a = bearer(r)
    tok_b = bearer(client.post("/auth/login", json={"email": b_mail, "password": password}))

    print("Who am I")
    r = client.get("/auth/me", headers=tok_a)
    check("GET /auth/me -> 200 with the right e-mail and name", r.status_code == 200 and r.json().get("email", "").lower() == a_mail and r.json().get("name") == "Anna Tan", r.text)
    check("GET /auth/me without a token -> 401", client.get("/auth/me").status_code == 401)
    check("GET /auth/me with a made-up token -> 401", client.get("/auth/me", headers={"Authorization": "Bearer abc.def.ghi"}).status_code == 401)

    print("Visitors and tokens")
    check("GET /documents without a token -> 401", client.get("/documents").status_code == 401)
    check("POST /documents without a token -> 401", client.post("/documents", files={"file": ("Ti.pdf", b"%PDF-1.4", "application/pdf")}).status_code == 401)
    check("POST /chat without a token -> 401", client.post("/chat", json={"conversation_id": "c1", "question": "Hi", "document_id": None}).status_code == 401)
    check("GET /chat/c1/history without a token -> 401", client.get("/chat/c1/history").status_code == 401)
    check("a new user has no documents", client.get("/documents", headers=tok_b).json() == [])

    if NO_MODELS:
        print("(upload and chat checks skipped: --no-models)")
    else:
        print("Documents belong to one user")
        r = upload(client, tok_a, "Leave_Policy.pdf", "application/pdf")
        doc_pdf = r.json() if r.status_code == 201 else {}
        check("user A uploads a PDF -> 201 with document_id, filename, chunks", r.status_code == 201 and {"document_id", "filename", "chunks"} <= set(doc_pdf) and doc_pdf.get("chunks", 0) > 0, f"{r.status_code} {r.text}")
        r = upload(client, tok_a, "Expense_Guide.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        check("user A uploads a Word file -> 201 with chunks", r.status_code == 201 and r.json().get("chunks", 0) > 0, f"{r.status_code} {r.text}")
        r = client.post("/documents", headers=tok_a, files={"file": ("notes.txt", b"hello", "text/plain")})
        check("a .txt file -> 422", r.status_code == 422, f"{r.status_code} {r.text}")
        r = client.post("/documents", headers=tok_a, files={"file": ("empty.docx", b"", "application/octet-stream")})
        check("an empty or damaged .docx -> 422, not 500", r.status_code == 422, f"{r.status_code} {r.text}")
        r = client.get("/documents", headers=tok_a)
        check("user A lists exactly two documents", r.status_code == 200 and sorted(d.get("filename") for d in r.json()) == ["Expense_Guide.docx", "Leave_Policy.pdf"], r.text)
        r = upload(client, tok_a, "Leave_Policy.pdf", "application/pdf")
        check("uploading the same file name again replaces it (still two documents)", r.status_code == 201 and len(client.get("/documents", headers=tok_a).json()) == 2, r.text)
        r = upload(client, tok_b, "Leave_Policy.pdf", "application/pdf")
        check("user B can upload a file with the same name -> 201", r.status_code == 201, f"{r.status_code} {r.text}")
        r = client.get("/documents", headers=tok_b)
        check("user B lists exactly one document (not the ones of user A)", r.status_code == 200 and len(r.json()) == 1, r.text)
        doc_b = r.json()[0] if r.status_code == 200 and r.json() else {}
        r = client.delete(f"/documents/{doc_pdf.get('document_id')}", headers=tok_b)
        check("user B deleting the document of user A -> 404", r.status_code == 404, f"{r.status_code} {r.text}")
        r = client.post("/chat", headers=tok_b, json={"conversation_id": f"c-{run}", "question": "How many days of annual leave?", "document_id": doc_pdf.get("document_id")})
        check("user B chatting about the document of user A -> 404", r.status_code == 404, f"{r.status_code} {r.text}")
        check("the documents of user A are still there", len(client.get("/documents", headers=tok_a).json()) == 2)

        print("Chatting with a document")
        conv = f"conv-{run}"
        question = {"conversation_id": conv, "question": "How many days of annual leave does a full-time employee get?", "document_id": doc_pdf.get("document_id")}
        r = client.post("/chat", headers=tok_a, json=question, timeout=180)
        body = r.json() if r.status_code == 200 else {}
        check("POST /chat -> 200 with answer, found, sources and turns_in_memory 1", r.status_code == 200 and isinstance(body.get("answer"), str) and body["answer"] and "found" in body and isinstance(body.get("sources"), list) and body.get("turns_in_memory") == 1, f"{r.status_code} {r.text}")
        r = client.post("/chat", headers=tok_a, json={**question, "question": "And how many can I carry over?"}, timeout=180)
        check("a second question: turns_in_memory 2", r.status_code == 200 and r.json().get("turns_in_memory") == 2, f"{r.status_code} {r.text}")
        r = client.get(f"/chat/{conv}/history", headers=tok_a)
        check("GET history -> 200, count 2, oldest question first", r.status_code == 200 and r.json().get("count") == 2 and r.json()["turns"][0]["question"] == question["question"], r.text)
        r = client.get(f"/chat/{conv}/history", headers=tok_b)
        check("user B reading the same conversation id sees nothing (count 0)", r.status_code == 200 and r.json().get("count") == 0, r.text)
        r = client.post("/chat", headers=tok_a, json={"conversation_id": conv, "question": "", "document_id": None})
        check("an empty question -> 422", r.status_code == 422, f"{r.status_code} {r.text}")
        r = client.post("/chat", headers=tok_a, json={"conversation_id": conv, "question": "x", "document_id": 999999999})
        check("a document id that does not exist -> 404", r.status_code == 404, f"{r.status_code} {r.text}")
        r = client.delete(f"/chat/{conv}", headers=tok_a)
        check("DELETE chat -> 204", r.status_code == 204, f"{r.status_code} {r.text}")
        r = client.get(f"/chat/{conv}/history", headers=tok_a)
        check("after deleting the chat the memory is empty (count 0)", r.status_code == 200 and r.json().get("count") == 0, r.text)
        check("deleting a chat that does not exist is still 204", client.delete(f"/chat/never-{run}", headers=tok_a).status_code == 204)

        print("Chatting without a document")
        r = client.post("/chat", headers=tok_a, json={"conversation_id": f"free-{run}", "question": "Say hello in one short sentence.", "document_id": None}, timeout=180)
        check("a question without a document -> 200 with an answer", r.status_code == 200 and bool(r.json().get("answer")) and r.json().get("turns_in_memory") == 1, f"{r.status_code} {r.text}")
        if FULL:
            free = f"full-{run}"
            for n in range(1, 33):
                r = client.post("/chat", headers=tok_a, json={"conversation_id": free, "question": f"Question {n}: what is {n}+{n}? Answer with the number only.", "document_id": None}, timeout=180)
            r2 = client.get(f"/chat/{free}/history", headers=tok_a)
            check("after 32 questions the memory holds 30 turns", r.json().get("turns_in_memory") == 30 and r2.json().get("count") == 30, f"{r.text[:80]} {r2.text[:80]}")
            check("the oldest remembered question is Question 3", r2.json()["turns"][0]["question"].startswith("Question 3:"), r2.text[:120])

        print("Three free questions for a visitor")
        session = f"guest-{run}"
        for n in (1, 2, 3):
            r = client.post("/chat/guest", json={"session_id": session, "question": "Name one colour."}, timeout=180)
            check(f"guest question {n} -> 200 with free_left {3 - n}", r.status_code == 200 and bool(r.json().get("answer")) and r.json().get("free_left") == 3 - n, f"{r.status_code} {r.text}")
        r = client.post("/chat/guest", json={"session_id": session, "question": "Name another colour."})
        check("guest question 4 -> 403 and no answer", r.status_code == 403 and "answer" not in r.text, f"{r.status_code} {r.text}")
        r = client.post("/chat/guest", json={"session_id": f"{session}-other", "question": ""})
        check("an empty guest question -> 422", r.status_code == 422, f"{r.status_code} {r.text}")

        print("Deleting documents")
        check("user B deletes their own document -> 204", client.delete(f"/documents/{doc_b.get('document_id')}", headers=tok_b).status_code == 204)
        check("deleting it again -> 404", client.delete(f"/documents/{doc_b.get('document_id')}", headers=tok_b).status_code == 404)
        check("deleting a document that does not exist -> 404", client.delete("/documents/999999999", headers=tok_a).status_code == 404)
        check("user A deletes a document -> 204", client.delete(f"/documents/{doc_pdf.get('document_id')}", headers=tok_a).status_code == 204)
        check("user A has one document left", len(client.get("/documents", headers=tok_a).json()) == 1)

    print("Awkward input never gives a 500")
    for payload in ({"email": "o'brien@example.test", "name": "Patrick O'Brien; DROP TABLE user_table;--", "password": password},
                    {"email": f"a{run}@example.test", "name": "Nurul A\u00efn", "password": "p\u00e4ssw\u00f6rd-12345"}):
        r = client.post("/auth/register", json=payload)
        check(f"register {payload['name'][:25]!r} -> not a 500", r.status_code < 500, f"{r.status_code} {r.text[:100]}")
    r = client.post("/auth/login", json={})
    check("login with an empty body -> 422", r.status_code == 422, f"{r.status_code} {r.text[:100]}")

    print("\nAll checks passed." if not failures else f"\n{failures} check(s) failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except httpx.ConnectError:
        print(f"Cannot reach the API at {BASE}. Start it first:  uvicorn api.main:app --port 8000")
        sys.exit(2)
