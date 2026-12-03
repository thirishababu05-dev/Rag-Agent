# RAG Design Patterns

## Naive RAG
Naive RAG embeds the user question, retrieves the top-k nearest chunks from a vector store, and passes them to the LLM as context. It is simple but fails when retrieval returns off-topic chunks, because the model still tries to answer from them.

## Corrective RAG
Corrective RAG adds a grading step after retrieval. An LLM judges each retrieved document for relevance. If none are relevant, the system rewrites the query and retrieves again instead of answering from bad context. After a fixed number of retries it answers that it does not know.

## Hybrid search
Dense vector search misses exact keyword matches such as product IDs, error codes and rare terms. Hybrid search combines dense retrieval with keyword search such as BM25, then merges results with reciprocal rank fusion. This improves recall on queries that mix semantics and exact terms.

## Query rewriting
User questions are often conversational or ambiguous. Rewriting them into standalone, keyword-rich search queries improves retrieval. Multi-query and HyDE are common variants.

## Reranking
A cross-encoder reranker rescores the top 20 to 50 candidates and keeps the best few. It is slower than vector search but more accurate, so it is applied only to a small candidate set.
