# PolicyPal

Chat with your own documents. Upload a PDF or Word file, ask questions in plain language, and get answers that show which page or section they came from.

PolicyPal is a multi-user retrieval-augmented generation (RAG) app with a Streamlit frontend, a FastAPI backend, and a LangGraph pipeline.

**Stack:** Python, FastAPI, Streamlit, LangChain, LangGraph, PostgreSQL, ChromaDB, Langfuse

## Features

- **Answers with sources.** Each document answer lists the passages it used, with the page number (PDF) or section heading (Word).
- **Says when it doesn't know.** If the document doesn't contain the answer, PolicyPal says so instead of guessing.
- **Private documents.** Each user's files, search index, and conversations are kept separate.
- **Follow-up questions.** The last 30 turns are remembered, so "what about part-time staff?" works.
- **Suggested questions.** Three starter questions are generated for each document.
- **Guest mode.** Visitors can ask three general questions before signing in.
- **Tracing.** Each chat question is recorded in Langfuse, including every pipeline step and model call.

## How it works

```mermaid
flowchart LR
    U[Streamlit app] -->|HTTP + JWT| A[FastAPI]
    A --> P[(PostgreSQL<br/>users, documents)]
    A --> G[LangGraph pipeline]
    G --> C[(ChromaDB<br/>one collection per document)]
    G --> M[Chat model]
    G --> L[Langfuse]
```

A document question goes through these steps:

1. **Rewrite:** turn a follow-up into a standalone question using the chat history.
2. **Retrieve:** search the selected document and drop passages with low relevance.
3. **Answer:** generate a reply from the retrieved passages only, reply to a greeting, or return a fixed "not found" message.
4. **Remember:** save the turn to the conversation memory.

A document question as recorded in Langfuse:

![Langfuse graph of a document question](docs/rag-trace.png)

## Getting started

You need Python 3.10 or later, PostgreSQL, an OpenAI API key, and a Langfuse project.

1. Install the dependencies in a virtual environment:

   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Create a PostgreSQL database named `policypal`, then run `schema.sql` in it.

   > **Warning:** `schema.sql` drops and recreates the tables, so running it again deletes all users and document records.

3. Copy `.env.example` to `.env` and fill in your database password, a long random `SECRET_KEY`, the model names, and your API keys.

4. Start the API and the app in two terminals:

   ```powershell
   uvicorn api.main:app --port 8000
   ```

   ```powershell
   streamlit run app.py
   ```

Try it with the files in `sample_documents/`, which describe policies at a fictional company.

## API

| Method | Route | Purpose |
| --- | --- | --- |
| `POST` | `/auth/register` | Create an account |
| `POST` | `/auth/login` | Get an access token |
| `GET` | `/auth/me` | Current user |
| `POST` | `/documents` | Upload a PDF or Word file |
| `GET` | `/documents` | List your documents |
| `DELETE` | `/documents/{document_id}` | Delete a document |
| `GET` | `/documents/{document_id}/suggestions` | Suggested questions |
| `POST` | `/chat` | Ask a question, with or without a document |
| `GET` | `/chat/{conversation_id}/history` | Read a conversation |
| `DELETE` | `/chat/{conversation_id}` | Delete a conversation |
| `POST` | `/chat/guest` | Ask as a guest |
| `GET` | `/health` | Health check |

With the API running, interactive documentation is at `http://127.0.0.1:8000/docs`.

## Design decisions

- **The frontend only talks to the API.** It never touches the database, vector store, or models directly.
- **Passwords and tokens.** Passwords are hashed with bcrypt. Logins return a signed JWT that expires after 60 minutes by default.
- **Another user's document returns `404`, not `403`.** This avoids revealing that the document exists.
- **Document text is treated as untrusted.** The prompt tells the model not to follow instructions found inside uploaded files.
- **Uploading the same filename again replaces the old version.** This prevents duplicate passages in search results.

## Tests

With the API running:

```powershell
python checks/api_smoke_test.py
```

The script covers registration, login, password storage, uploads, separation between users, chat memory, and the guest limit. Add `--no-models` to skip the checks that call a model, or `--full` to also test the 30-turn memory limit. It creates new test users in your database on each run.

## Limitations

- Conversations and guest counts are held in memory, so they reset when the API restarts and aren't shared between API processes.
- Scanned PDFs without a text layer aren't supported.

## Project structure

```text
app.py, client.py    Streamlit frontend and its API client
api/                 Routes, validation, authentication, database access
rag/                 Document loading, vector store, LangGraph pipeline, tracing
checks/              API smoke test
sample_documents/    Example files to upload
schema.sql           Database tables
```

## Acknowledgements

Built from a starter template from the MARA and SHRDC generative AI programme, which supplied the project outline, the database and model helpers (`api/db.py`, `rag/llm.py`), the smoke test, and the sample documents.
