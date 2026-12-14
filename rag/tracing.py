"""Langfuse tracing.

Each chat question produces one trace, tagged with the user id and the conversation id.
Keys are read from LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_HOST in .env.
"""

import os
from contextlib import contextmanager
from typing import Iterator, List, Union

from dotenv import load_dotenv
from langfuse import get_client, propagate_attributes
from langfuse.langchain import CallbackHandler

load_dotenv(override=True)


def tracing_on() -> bool:
    """Return True when Langfuse public and secret keys are configured in .env."""
    return bool(
        os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")
    )


def flush() -> None:
    """Flush pending Langfuse traces safely without crashing API requests."""
    if not tracing_on():
        return
    try:
        get_client().flush()
    except Exception:
        pass


@contextmanager
def langfuse_trace(
    trace_name: str,
    session_id: str,
    user_id: Union[int, str],
) -> Iterator[List[CallbackHandler]]:
    """Yield LangChain callbacks and attach numeric user_id (never email) and session_id."""
    if not tracing_on():
        yield []
        return

    handler = CallbackHandler()
    try:
        with propagate_attributes(
            trace_name=trace_name,
            session_id=str(session_id),
            user_id=str(user_id),
        ):
            yield [handler]
    finally:
        flush()
