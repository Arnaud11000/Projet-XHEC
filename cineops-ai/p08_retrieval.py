import ollama
import numpy as np

#fonction qui va vectoriser chaque texte reçu en input
def embed(text):
    response = ollama.embed(
        model="embeddinggemma",
        input=text
    )
    return np.array(response.embeddings[0])

#fonction qui calcule la similarité cosinus entre 2 vecteurs 
def cosine_similarity(u, v):
    return np.dot(u,v)/np.linalg.norm(u)*np.linalg.norm(v)

documents = [
    "Tickets can be refunded up to 2 hours before the screening.",
    "Cinema tickets cost 14 euros per person.",
    "Loyalty members receive a 10% discount.",
    "The cinema opens at 10 AM every day."
]

#vectorisation de chacun des documents
document_vectors = [embed(doc) for doc in documents]

#fonction qui prendre en input la requête client et sort les k
#documents les plus pertinents
def search_documents(query: str, k: int = 2):

    query_vector = embed(query)
    scores = []

    for doc, vector in zip(documents, document_vectors):
        score = cosine_similarity(query_vector, vector)
        scores.append((doc, score))

    scores.sort(key=lambda x: x[1], reverse=True)

    return [doc for doc, score in scores[:k]]