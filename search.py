# search.py

from sentence_transformers import SentenceTransformer
import numpy as np

# Sample corpus - documents to search over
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

# Load pre-trained embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Embed all documents
embeddings = model.encode(corpus)

# Cosine similarity function
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Search function
def search(query, top_k=3):
    query_embedding = model.encode(query)
    
    similarities = []
    for i, doc_embedding in enumerate(embeddings):
        sim = cosine_similarity(query_embedding, doc_embedding)
        similarities.append((i, sim, corpus[i]))
    
    similarities.sort(key=lambda x: x[1], reverse=True)
    
    return similarities[:top_k]

# Interactive search
print("Semantic Search Engine")
print("=" * 40)
print(f"Loaded {len(corpus)} documents")
print("Type 'quit' to exit\n")

while True:
    query = input("Search: ")
    if query.lower() == 'quit':
        break
    
    results = search(query)
    print()
    for idx, score, doc in results:
        print(f"  [{score:.4f}] {doc}")
    print()