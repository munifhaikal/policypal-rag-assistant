"""Opens one PostgreSQL connection per request."""
import os

import psycopg
from dotenv import load_dotenv

load_dotenv()


def get_connection() -> psycopg.Connection:
    # autocommit=True: every statement commits by itself. For several statements that must succeed or fail
    # together use:  with conn.transaction():  ...
    return psycopg.connect(
        host=os.environ["DB_HOST"],
        port=os.environ["DB_PORT"],
        dbname=os.environ["DB_NAME"],
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        autocommit=True,
    )


def get_conn():
    """FastAPI dependency: open a connection for the request, close it afterwards."""
    conn = get_connection()
    try:
        yield conn
    finally:
        conn.close()
