-- PolicyPal PostgreSQL Schema
-- Re-runnable in pgAdmin Query Tool: drops child tables before parent tables.

DROP TABLE IF EXISTS documents CASCADE;
DROP TABLE IF EXISTS user_table CASCADE;

CREATE TABLE user_table (
    user_id       SERIAL PRIMARY KEY,
    user_email    VARCHAR(255) NOT NULL CHECK (position('@' in user_email) > 1),
    user_name     VARCHAR(255) NOT NULL CHECK (length(btrim(user_name)) > 0),
    password_hash TEXT NOT NULL CHECK (length(password_hash) >= 40),
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Enforce case-insensitive email uniqueness (upper and lower case are the same address)
CREATE UNIQUE INDEX idx_user_table_email_lower ON user_table (LOWER(user_email));

CREATE TABLE documents (
    document_id     SERIAL PRIMARY KEY,
    user_id         INTEGER NOT NULL REFERENCES user_table(user_id) ON DELETE CASCADE,
    filename        VARCHAR(512) NOT NULL CHECK (length(btrim(filename)) > 0),
    collection_name VARCHAR(512) NOT NULL CHECK (length(btrim(collection_name)) >= 3),
    chunks          INTEGER NOT NULL CHECK (chunks > 0),
    uploaded_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_documents_user_filename UNIQUE (user_id, filename)
);

CREATE INDEX idx_documents_user_id ON documents (user_id);
