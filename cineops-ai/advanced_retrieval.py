#Voici une limite de notre retrieval.py actuel:
#il retourne systématiquement 2 voisins, même lorsque ce n'est pas
#nécessaire.
#Si un client demande: "est-ce que, dans le cinéma, y a un toboggan
#dans lequel Donald Trump exécute compulsivement le 6/7 ?"
#même pour cette question absurde, notre retrieval sortira les 2 
#documents les plus proches vectoriellement au sens de la similarité
#cosinus. Pourtant, il n'y en a évidemment aucun qui répondra à cette
#question.
#L'intérêt ici est donc de fixer un seuil minimal de similarité 
#similarity threshold

import ollama
import chromadb

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(
    name="cinema_policies",
    embedding_function=None
)


def search_documents(
    query: str,
    k: int = 3,
    threshold: float = 0.5
):

    response = ollama.embed(
        model="embeddinggemma",
        input=query
    )

    results = collection.query(
        query_embeddings=response.embeddings,
        n_results=k,
        include=["documents", "distances", "metadatas"]
    )

    #.query() c'est une méthode de chromaDB qui permet d'interroger
    #notre base vectorielle pour retrouver les chunks les plus proches
    #sémantiquement de la question utilisateur.
    #ChromaDB permet le batch querying:
    #soumettre plusieurs questions simultanément. Les résultats sont 
    #donc sous forme de liste imbriquées. Exemple avec 2 questions,
    #l'ouput de .query() sera:

    #results={
    #"documents": [ ["chunk A", "chunk B", "chunk C"],
    #               ["chunk B", "chunk E", "chunk K"] ],
    #"distances": [ [0.12, 0.25, 0.38], [0.26, 0.34, 0.55]],
    #
    #"metadatas": ....
    #}

    relevant_documents = []

    for doc, distance, metadata in zip(
        results["documents"][0],
        results["distances"][0],
        results["metadatas"][0]
    ): #on met 0 car meme avec une seule question, on a 
        #{documents: [ [chunk A, chunk B, chunk C] ]}. Avec plusieurs
        # queries la fonction marche pas, faut revoir la fonction.

        similarity = 1 - distance #par défaut, chromaDB retourne 
        #la distance cosinus et pas la similarité cosinus. 
        #Distance cos = 1 - similarité cos.

        if similarity >= threshold:
            relevant_documents.append({
                "content": doc,
                "similarity": similarity,
                "metadata": metadata
            })

    return relevant_documents


if __name__ == "__main__":

    query = input("Customer: ")

    results = search_documents(query)

    for result in results:
        print(result)
        print("-" * 50)
