import ollama
import numpy as np

def embed(text):
    response = ollama.embed(
        model="embeddinggemma",
        input=text
    )
    return np.array(response.embeddings[0])

def cosine_similarity(u, v):
    return np.dot(u,v)/np.linalg.norm(u)*np.linalg.norm(v)

documents = [
    "Tickets can be refunded up to 2 hours before the screening.",
    "Cinema tickets cost 14 euros per person.",
    "Loyalty members receive a 10% discount.",
    "The cinema opens at 10 AM every day."
]

document_vectors = [embed(doc) for doc in documents]

def search_documents(query: str, k: int = 2):

    query_vector = embed(query)
    scores = []

    for doc, vector in zip(documents, document_vectors):
        score = cosine_similarity(query_vector, vector)
        scores.append((doc, score))

    scores.sort(key=lambda x: x[1], reverse=True)

    return [doc for doc, score in scores[:k]]