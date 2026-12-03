# Vector Databases

## pgvector
pgvector is a PostgreSQL extension that adds a vector column type and similarity operators. It lets you keep embeddings next to relational data and use SQL filters, joins and transactions. It supports two index types: HNSW and IVFFlat.

## HNSW vs IVFFlat
HNSW is recommended for most production workloads because it gives a better speed-recall tradeoff than IVFFlat and does not need to be trained on existing data. IVFFlat builds faster and uses less memory but requires data to exist before the index is created, and its recall depends on the number of lists and probes. In pgvector, the regular vector type indexes up to 2000 dimensions.

## Pinecone
Pinecone is a fully managed vector database. It handles scaling, replication and metadata filtering without you running infrastructure. It suits teams that want zero operations overhead.

## Vertex AI Vector Search
Vertex AI Vector Search is Google Cloud's managed approximate nearest neighbor service, designed for very large corpora and low latency. It integrates with the rest of Google Cloud and works well alongside Gemini embeddings.

## Choosing
Use pgvector when you already run Postgres and have up to a few million vectors. Use Pinecone or Vertex AI Vector Search when you need managed scaling and very high throughput.
