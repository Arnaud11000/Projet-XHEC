import ollama
from retrieval import search_documents

query = input("Customer: ")

# Retrieval des k documents les plus pertinents pour
# répondre à la question.

relevant_documents = search_documents(query, k=2)

context = "\n".join(relevant_documents)

#Cette commande sert à transformer une liste de documents en uen seule
#chaîne de caractère, en séparant chaque document par 
#un retour à la ligne avec \n

# Generation
response = ollama.chat(
    model="qwen3:4b",
    messages=[
        {
            "role": "system",
            "content": (
                "You are a cinema customer support assistant. "
                "Answer using only the provided context. "
                "If the information is missing, say you don't know."
            )
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion:\n{query}"
        }
    ],
    think=False,
    options={"temperature": 0}
)

print("Retrieved documents:", relevant_documents)
print("Answer:", response.message.content)