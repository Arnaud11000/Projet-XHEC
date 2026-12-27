#Ce nouveau fichier va remplacer fonctionnellement retrieval.py. 
# Au lieu de calculer nous-mêmes les similarités cosinus 
# et de trier les résultats avec NumPy, on va déléguer
# ces opérations à ChromaDB !

import ollama
import chromadb

# Connexion à la base vectorielle existante
client = chromadb.PersistentClient(path="./chroma_db")

#On récupèrel a collection déjà créée dans index_documents, pas
#besoin de refaire des embeddings.
collection = client.get_collection(
    name="cinema_documents",
    embedding_function=None
)


def search_documents(query: str, k: int = 2):

    # Vectorisation de la question
    response = ollama.embed(
        model="embeddinggemma",
        input=query
    )

    # Recherche parmi la collection des K documents les plus proches
    # de la question embedded !
    results = collection.query(
        query_embeddings=response.embeddings,
        n_results=k,
        include=["documents", "distances"] #ce sont des noms de strings
    ) # requis par l'API ChromaDB. Une fonction d'une API c'est n'impote quelle méthode, fonction,
    #paramètre qu'une bibliothèque expose pour permettre à un développeur de l'utiliser
    #exemple: np.exp() c'est une fonction de l'API Python de NumPy.
    

    return results["documents"][0]
    #results["documents"]=[ [documents pour rep à la question 1], 
    # [documents pour rep à la question 2], ... ]. Ici on rep qu'a une seule
    # question, on a [ [doc] ], nous on veut une liste, pas une liste de liste,
    # car ensuite on va concaténer avec "\n".join(), et ca retournerait
    # une erreur.


#si jamais on exec directement le code vector_retrival.py, on aura
#__name__ = "__main__", donc faudra demander la query à l'user.
#si c'est exec par un autre code, __name__= "vector_retrieval"
#et donc tout ca ne se déclenche pas.
if __name__ == "__main__":
    query = input("Customer: ")
    documents = search_documents(query)

    for doc in documents:
        print(doc)