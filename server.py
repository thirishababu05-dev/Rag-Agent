"""LangServe API. Run: uvicorn app.server:app --reload"""
from fastapi import FastAPI
from langserve import add_routes

from app.graph import graph

app = FastAPI(title="Gemini RAG Agent", version="0.1.0")

# Gives you /rag/invoke, /rag/stream, /rag/playground, /rag/input_schema
add_routes(app, graph, path="/rag")


@app.get("/health")
def health():
    return {"status": "ok"}
