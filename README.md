# Semantic Search Engine: An Embedding-Based Approach

## Abstract

This repository implements a semantic search engine using dense vector embeddings and cosine similarity. Unlike traditional keyword-based search, this system retrieves documents by meaning—matching queries like "internet problems" to documents containing "WiFi connection was slow" despite zero lexical overlap. We demonstrate how pre-trained transformer models convert text to high-dimensional vectors where semantic similarity translates to geometric proximity.

## 1. Introduction

### 1.1 The Search Problem

Traditional search engines rely on keyword matching: a query "internet problems" searches for documents containing those exact words. This approach fails when users and documents express the same concept using different vocabulary—a phenomenon known as the vocabulary mismatch problem.

### 1.2 Semantic Search

Semantic search addresses this by representing both queries and documents as dense vectors in a shared embedding space. Documents with similar meanings cluster together, enabling retrieval based on conceptual similarity rather than lexical overlap.

### 1.3 Core Insight

In a well-trained embedding space:
- "WiFi" and "internet" are nearby vectors
- "broken" and "not working" are nearby vectors
- "beach" and "ocean" are nearby vectors

This geometric property enables semantic matching without explicit synonym lists or rule engineering.

## 2. Background

### 2.1 What Are Embeddings?

Embeddings are learned numerical representations that map discrete objects (words, sentences, documents) to continuous vector spaces. A sentence embedding converts variable-length text into a fixed-size vector (e.g., 384 dimensions) that captures its semantic content.

### 2.2 Sentence Transformers

We use `all-MiniLM-L6-v2`, a sentence transformer model that:
- Encodes sentences to 384-dimensional vectors
- Was trained on over 1 billion sentence pairs
- Optimizes for semantic similarity tasks
- Balances quality and speed (22M parameters)

### 2.3 Cosine Similarity

To measure semantic similarity between vectors, we use cosine similarity:
```
cosine_similarity(a, b) = (a · b) / (||a|| × ||b||)
```

Properties:
- Range: [-1, 1] (for normalized vectors, typically [0, 1] for text)
- 1.0 = identical meaning
- 0.0 = unrelated
- Magnitude-invariant (focuses on direction, not length)

## 3. Architecture

### 3.1 System Components
```
┌─────────────────────────────────────────────────────────────┐
│                    INDEXING PHASE                           │
├─────────────────────────────────────────────────────────────┤
│  Corpus ──► Sentence Transformer ──► Document Embeddings    │
│                                         (N × 384 matrix)    │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                    QUERY PHASE                              │
├─────────────────────────────────────────────────────────────┤
│  Query ──► Sentence Transformer ──► Query Embedding         │
│                                        (1 × 384 vector)     │
│                                                             │
│  Query Embedding + Document Embeddings ──► Cosine Scores    │
│                                                             │
│  Cosine Scores ──► Sort ──► Top-K Results                   │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 Algorithm
```
ALGORITHM: Semantic Search
INPUT: Query Q, Corpus C, Model M, Parameter K
OUTPUT: Top-K most similar documents

INDEXING (one-time):
1. FOR each document d in C:
   - embedding[d] = M.encode(d)
2. Store embeddings matrix E

SEARCH (per query):
1. query_vec = M.encode(Q)
2. FOR each document d in C:
   - scores[d] = cosine_similarity(query_vec, embedding[d])
3. SORT scores descending
4. RETURN top K documents with scores
```

## 4. Implementation

### 4.1 Corpus

We use a sample corpus of hotel reviews to demonstrate the system:
```python
corpus = [
    "The hotel room was clean and spacious with a great view",
    "Breakfast buffet had a wide variety of fresh options",
    "The pool area was crowded but well maintained",
    "Staff at the front desk were friendly and helpful",
    "Air conditioning in the room was not working properly",
    "Location was perfect, walking distance to the beach",
    "The restaurant served delicious local cuisine",
    "Checkout process was quick and efficient",
    "WiFi connection was slow and unreliable",
    "The spa services were relaxing and affordable"
]
```

### 4.2 Core Functions

| Function | Purpose |
|----------|---------|
| `model.encode()` | Converts text to 384-dim embedding vector |
| `cosine_similarity(a, b)` | Computes semantic similarity between vectors |
| `search(query, top_k)` | Returns top-K most similar documents |

### 4.3 Embedding Dimensions
```
Corpus size: 10 documents
Embedding shape: (10, 384)
Each document → 384 floating-point values
```

## 5. Results

### 5.1 Semantic Matching Examples

| Query | Top Result | Score | Lexical Overlap |
|-------|-----------|-------|-----------------|
| "internet problems" | "WiFi connection was slow and unreliable" | 0.484 | None |
| "good food" | "The restaurant served delicious local cuisine" | 0.446 | None |
| "broken AC" | "Air conditioning in the room was not working properly" | 0.609 | None |
| "near the ocean" | "Location was perfect, walking distance to the beach" | 0.541 | None |
| "massage" | "The spa services were relaxing and affordable" | 0.430 | None |
| "morning meal" | "Breakfast buffet had a wide variety of fresh options" | 0.442 | None |
| "place to swim" | "The pool area was crowded but well maintained" | 0.378 | None |

### 5.2 Analysis

**Zero Lexical Overlap**: In every test case, the correct document was retrieved despite sharing no words with the query. This demonstrates true semantic understanding.

**Score Distribution**: 
- Strong matches: 0.4 - 0.6
- Weak matches: 0.1 - 0.2
- The gap between top result and second result indicates confident retrieval

**Conceptual Bridging**:
- "internet" → "WiFi" (technology synonyms)
- "ocean" → "beach" (geographic association)
- "morning meal" → "breakfast" (temporal + semantic)
- "massage" → "spa" (service category)

## 6. Discussion

### 6.1 Why This Works

The sentence transformer was trained on millions of text pairs labeled as similar or dissimilar. Through this training, it learned:
- Synonyms occupy nearby regions
- Related concepts cluster together
- Context modifies meaning appropriately

### 6.2 Comparison with Keyword Search

| Aspect | Keyword Search | Semantic Search |
|--------|---------------|-----------------|
| "internet problems" → WiFi doc | ❌ Fails | ✅ Works |
| Speed | Very fast | Slower (embedding computation) |
| Index size | Inverted index | Dense vectors |
| Handling typos | Poor | Robust |
| Multilingual | Requires translation | Can work cross-lingually |

### 6.3 Limitations

1. **Computational cost**: Embedding generation requires neural network inference
2. **No exact match guarantee**: May miss documents requiring precise terminology
3. **Black box similarity**: Hard to explain why two documents matched
4. **Context window**: Limited by model's maximum input length

### 6.4 Connection to RAG

This semantic search forms the **Retrieval** component of Retrieval-Augmented Generation (RAG):
```
RAG Pipeline:
1. User asks question
2. Semantic search retrieves relevant documents  ← This project
3. Retrieved docs + question sent to LLM
4. LLM generates answer grounded in retrieved context
```

## 7. Usage

### Installation
```bash
git clone https://github.com/sgg21004/Embeddings-Semantic-Engine.git
cd Embeddings-Semantic-Engine
pip install sentence-transformers numpy
```

### Run
```bash
python search.py
```

### Interactive Mode
```
Semantic Search Engine
========================================
Loaded 10 documents
Type 'quit' to exit

Search: internet problems

  [0.4838] WiFi connection was slow and unreliable
  [0.1347] Air conditioning in the room was not working properly
  [0.0858] Checkout process was quick and efficient

Search: quit
```

## 8. Extending the System

### 8.1 Scaling Up

For larger corpora, consider:
- **FAISS**: Facebook's library for efficient similarity search
- **Pinecone/Weaviate**: Managed vector databases
- **Approximate Nearest Neighbors**: Trade accuracy for speed

### 8.2 Improving Quality

- Use domain-specific models (e.g., fine-tuned on hotel reviews)
- Implement hybrid search (combine semantic + keyword)
- Add re-ranking with cross-encoder models

## 9. Conclusion

We built a semantic search engine that retrieves documents by meaning rather than keywords. Using pre-trained sentence transformers and cosine similarity, the system successfully matches queries to relevant documents with zero lexical overlap. This foundational technique powers modern search systems, recommendation engines, and forms the retrieval component of RAG architectures.

## References

1. Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *EMNLP*.

2. Mikolov, T., et al. (2013). Efficient Estimation of Word Representations in Vector Space. *ICLR*.

3. Johnson, J., Douze, M., & Jégou, H. (2019). Billion-scale similarity search with GPUs. *IEEE Transactions on Big Data*.

4. Karpukhin, V., et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering. *EMNLP*.

## License

MIT

---

*Built as part of a systematic study of foundational AI/ML concepts.*