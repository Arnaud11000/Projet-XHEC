import ollama
import numpy as np

#la bibliothèque Python ollama envoie une requête HTTP contenant
#un JSON au serveur local, comme avec ollama.chat(), mais
#cette fois-ci, utilise l'endpoint /api/embed pour obtenir un
#vecteur numérique. Le serveur Ollama vectorise la question, et on 
#la récupère sur notre client.
def embed(text):
    response = ollama.embed(
        model="embeddinggemma",
        input=text
    )
    #on récupère le vecteur retourné par le serveur et on le transforme
    #en tableau pour pouvoir faire des opérations mathématiques dessus.
    #on fait [0] car response.embeddings est une liste de vecteurs.
    return np.array(response.embeddings[0])

#Similarité cosinus
def cosine_similarity(u, v):
    return np.dot(u, v) / (
        np.linalg.norm(u) * np.linalg.norm(v)
    )


documents = [
    "Tickets can be refunded up to 2 hours before the screening.",
    "Cinema tickets cost 14 euros per person.",
    "Loyalty members receive a 10% discount.",
    "The cinema opens at 10 AM every day."
]

# Vectorisation des documents. On les vectorise les uns après les autres,
# mais on les stocke. Les seuls calculs qu'on fait après sont les
# similarité cosinus.

document_vectors = [embed(doc) for doc in documents]

# Question du client
query = input("Customer: ")
query_vector = embed(query)

# Calcul des similarités
for doc, vector in zip(documents, document_vectors):

    score = cosine_similarity(query_vector, vector)

    print(round(score, 4), doc)