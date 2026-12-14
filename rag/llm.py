"""Chat and embedding models, configured from .env."""

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings

load_dotenv(override=True)


@lru_cache(maxsize=1)
def get_llm():
    return init_chat_model(
        model=os.environ.get("LLM_MODEL"),
        model_provider=os.environ.get("LLM_PROVIDER"),
    )


@lru_cache(maxsize=1)
def get_embedding_model():
    return init_embeddings(
        model=os.environ.get("EMBED_MODEL"),
        provider=os.environ.get("EMBED_PROVIDER"),
    )
