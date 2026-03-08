
# Semantic Search with Fuzzy Clustering and Semantic Cache

## Overview

This project implements a lightweight **semantic search system** built on the **20 Newsgroups dataset (~20k documents)**. The system uses **vector embeddings, soft clustering, and a custom semantic caching mechanism** to efficiently retrieve relevant documents and avoid redundant computations for similar queries.

Unlike traditional caching systems that rely on exact string matches, this system uses **vector similarity** to detect semantically equivalent queries. This enables the cache to respond correctly even when the same question is phrased differently.

The system is exposed through a **FastAPI service** that provides endpoints for querying the system and managing the cache.

---

# Architecture

High-level system flow:

```
User Query
   ↓
FastAPI API
   ↓
Query Embedding (Sentence Transformers)
   ↓
Cluster Prediction (Gaussian Mixture Model)
   ↓
Semantic Cache Lookup
   ↓
Cache Hit? ── Yes → Return Cached Result
      │
      No
      ↓
FAISS Vector Search
      ↓
Retrieve Top Documents
      ↓
Store Result in Cache
      ↓
Return Response
```

---

# Dataset

Dataset used:

**20 Newsgroups Dataset**

~20,000 Usenet posts across **20 topic categories**.

Dataset source:
[https://archive.ics.uci.edu/dataset/113/twenty+newsgroups](https://archive.ics.uci.edu/dataset/113/twenty+newsgroups)

---

# Design Decisions

## Text Preprocessing

Minimal preprocessing was applied:

* Lowercasing
* Removing excessive whitespace
* Removing special characters

Headers, footers, and quoted replies were removed using:

```
fetch_20newsgroups(remove=("headers","footers","quotes"))
```

Reason:

These components introduce **author-specific noise** rather than topic information, which harms clustering and semantic search quality.

---

# Embedding Model

Model used:

```
sentence-transformers/all-MiniLM-L6-v2
```

Reasons for this choice:

* Lightweight (384-dimensional embeddings)
* Fast inference on CPU
* Strong semantic similarity performance
* Widely used in production semantic search systems

Each document in the corpus is converted into a **384-dimensional embedding vector**.

---

# Vector Database

Vector search is implemented using **FAISS (Facebook AI Similarity Search)**.

Index type:

```
IndexFlatIP
```

Cosine similarity is used by normalizing embeddings before indexing.

FAISS enables efficient **nearest-neighbor retrieval across ~18k document embeddings**.

---

# Fuzzy Clustering

To capture the **overlapping semantic structure** of the dataset, we use:

**Gaussian Mixture Models (GMM)**

Unlike K-Means, GMM provides **soft cluster assignments**, meaning each document belongs to multiple clusters with different probabilities.

Example cluster distribution:

```
Document X

Cluster 2 → 0.58
Cluster 7 → 0.31
Cluster 3 → 0.11
```

This reflects the reality that documents often span multiple topics.

The dominant cluster is used for **cache partitioning**.

The number of clusters was set to 15 to capture the underlying semantic overlap within the 20 Newsgroups corpus while avoiding excessive fragmentation. Since topics such as politics, firearms, and law frequently overlap, fewer clusters encourage broader semantic groupings. Gaussian Mixture Models allow documents to belong to multiple clusters through probability distributions, capturing these overlaps effectively.

The cache is partitioned by dominant cluster to reduce lookup complexity. Instead of comparing incoming queries against the entire cache, comparisons are restricted to entries within the same cluster. This reduces average lookup complexity from O(N) to approximately O(N / K), where K is the number of clusters.
---

# Semantic Cache Design

Traditional caching:

```
query → exact match → result
```

This fails when the same question is asked differently.

Our system implements **semantic caching**:

```
query → embedding → vector similarity → cached result
```

Example:

```
"space shuttle launch"
"nasa shuttle launch"
```

Both queries map to nearly identical embeddings and therefore reuse the same cached result.

---

# Cache Data Structure

Each cache entry stores:

```
{
 query_text
 embedding
 result
 cluster
}
```

Cache lookup process:

1. Embed incoming query
2. Predict cluster using GMM
3. Compare only with cache entries in the same cluster
4. Compute cosine similarity
5. If similarity > threshold → cache hit

---

# Similarity Threshold

Cache matching threshold:

```
0.85
```

Tradeoff:

| Threshold | Behavior                   |
| --------- | -------------------------- |
| 0.70      | Many hits, lower precision |
| 0.80      | Balanced                   |
| 0.85      | High semantic accuracy     |
| 0.90      | Very strict matching       |

This threshold controls how aggressively the system reuses cached results.

---

# FastAPI Endpoints

## Query Endpoint

```
POST /query
```

Request:

```json
{
 "query": "space shuttle launch"
}
```

Response:

```json
{
 "query": "space shuttle launch",
 "cache_hit": true,
 "matched_query": "space shuttle launch",
 "similarity_score": 0.99,
 "result": [...],
 "dominant_cluster": 6
}
```

---

## Cache Statistics

```
GET /cache/stats
```

Example response:

```json
{
 "total_entries": 3,
 "hit_count": 4,
 "miss_count": 2,
 "hit_rate": 0.66
}
```

---

## Cache Reset

```
DELETE /cache
```

Clears the cache and resets statistics.

---

# Project Structure

```
semantic-cache-system
│
├── app
│   ├── main.py
│   ├── routes.py
│   └── schemas.py
│
├── core
│   ├── embedding_model.py
│   ├── vector_store.py
│   ├── clustering.py
│   ├── semantic_cache.py
│   └── retrieval.py
│
├── pipeline
│   ├── dataset_loader.py
│   ├── preprocessing.py
│   ├── build_corpus.py
│   ├── build_embeddings.py
│   └── build_clusters.py
│
├── models
│
├── requirements.txt
└── README.md
```

---

# Running the System

## 1. Install Dependencies

```
pip install -r requirements.txt
```

---

## 2. Build Dataset and Models

Run pipeline scripts:

```
python -m pipeline.build_corpus
python -m pipeline.build_embeddings
python -m pipeline.build_clusters
```

---

## 3. Start API Server

```
uvicorn app.main:app --reload
```

Server will run at:

```
http://127.0.0.1:8000
```

API documentation available at:

```
http://127.0.0.1:8000/docs
```

---

# Key Features

* Semantic search using transformer embeddings
* FAISS vector database
* Soft clustering with Gaussian Mixture Models
* Cluster-aware semantic caching
* Query similarity detection
* FastAPI-based service interface

---

# Future Improvements

Possible enhancements:

* Cluster count selection using BIC/AIC
* Persistent cache storage
* Approximate FAISS indexes for larger corpora
* Cache eviction strategies (LRU / LFU)
* Distributed vector storage

---

# Conclusion

This project demonstrates a **complete semantic retrieval pipeline** combining:

* modern embedding models
* vector search
* probabilistic clustering
* semantic caching
* production-ready API deployment

The result is a system capable of **efficient semantic query handling while minimizing redundant computation**.

---

