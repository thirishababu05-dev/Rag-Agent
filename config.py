import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.rate_limiters import InMemoryRateLimiter

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBED_MODEL = os.getenv("EMBED_MODEL", "models/gemini-embedding-001")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))
PG_CONN = os.getenv("PG_CONN", "postgresql+psycopg://rag:rag@localhost:5432/rag")
COLLECTION = "rag_docs"


@lru_cache
def get_llm(temperature: float = 0.0):
    from langchain_google_genai import ChatGoogleGenerativeAI

    # Keep a little room below Gemini's common free-tier request-per-minute
    # limit. The cached LLM shares this limiter across graph and eval calls.
    limiter = InMemoryRateLimiter(
        requests_per_second=0.2,
        check_every_n_seconds=0.1,
        max_bucket_size=1,
    )
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        temperature=temperature,
        rate_limiter=limiter,
    )


@lru_cache
def get_embeddings():
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, output_dimensionality=EMBED_DIM)


@lru_cache
def get_vectorstore():
    from langchain_postgres import PGVector

    return PGVector(
        embeddings=get_embeddings(),
        collection_name=COLLECTION,
        connection=PG_CONN,
        use_jsonb=True,
    )
