import ollama
import chromadb

documents = [
    "Customers are eligible for a refund if they request it at least 2 hours before the screening starts.",
    "Cinema tickets cost 14 euros per person.",
    "Loyalty members receive a 10% discount.",
    "The cinema opens at 10 AM every day."
]

# Connexion à la base vectorielle locale
client = chromadb.PersistentClient(path="./chroma_db")
#ici, c'est comme si on avait: 
#if ./chroma_db exists : 
#   créer_la_base
#client = connecter_a_la_base("./chroma_db")

#chromadb.Client() stocke la base vectorielle uniquement en RAM.
#Ajouter Persistent la stocke sur le disque dur.

# Création de la collection, i.e un groupe logique de documents/embeddings.
collection = client.get_or_create_collection(
    name="cinema_documents",
    embedding_function=None,
    configuration={"hnsw": {"space": "cosine"}}
)
#algorithme hnsw qui crée un graphe entre les embeddings
  #pour ne pas avoir à calculer les similarités cosinus
  #entre la question et TOUS les embeddings.

# Vectorisation des documents avant de les envoyer dans la collection
# de ChromaDB.
response = ollama.embed(
    model="embeddinggemma",
    input=documents
)

# Stockage ou actualisation des documents et des embeddings
collection.upsert(
    ids=["doc_1", "doc_2", "doc_3", "doc_4"],
    documents=documents,
    embeddings=response.embeddings
)

print("Indexed documents:", collection.count())