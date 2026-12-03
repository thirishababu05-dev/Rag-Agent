# Evaluating RAG Systems

## Evaluate retrieval and generation separately
A RAG system can fail in retrieval (wrong chunks) or in generation (ignoring or distorting good chunks). Measuring them separately tells you which part to fix.

## Retrieval metrics
Context precision measures how much of the retrieved context is relevant. Context recall measures whether the retrieved context contains everything needed to answer. Classic ranking metrics such as hit rate and MRR apply when you have labeled relevant documents.

## Generation metrics
Faithfulness, also called groundedness, measures whether every claim in the generated answer is supported by the retrieved context. Answer relevance measures whether the answer actually addresses the question. Correctness compares the answer against a reference answer.

## LLM-as-judge
Using an LLM to score outputs scales better than human review. To keep judges reliable, use binary or narrow rubric scores, ask for a short reason, use a strong judge model, and spot-check judgments against human labels.

## Tooling
LangSmith stores datasets, traces every run and compares experiments side by side. Ragas provides ready-made RAG metrics. Run evaluations on every change to prompts, chunking or retrieval settings to catch regressions.
