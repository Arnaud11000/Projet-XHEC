# ATTENTION: LE CODE CI DESSOUS DONNE LIEU A UNE BOUCLE DE RAISONNEMENT:
# I.E IL GENERE ENORMEMENT DE TOKENS EN SE CONTREDISANT CONTINUELLEMENT
# AVANT DE FORMULER SA REPONSE FINALE.
 
# import ollama
# from retrieval import search_documents

# query = input("Customer: ")

# # Retrieval des k documents les plus pertinents pour
# # répondre à la question.

# relevant_documents = search_documents(query, k=2)

# context = "\n".join(relevant_documents)

# #Cette commande sert à transformer une liste de documents en uen seule
# #chaîne de caractère, en séparant chaque document par 
# #un retour à la ligne avec \n

# # Generation
# response = ollama.chat(
#     model="qwen3:4b",
#     messages=[
#         {
#             "role": "system",
#             "content": (
#                 "You are a cinema customer support assistant. "
#                 "Answer using only the provided context. "
#                 "If the information is missing, say you don't know."
#             )
#         },
#         {
#             "role": "user",
#             "content": f"Context:\n{context}\n\nQuestion:\n{query}"
#         }
#     ],
#     think=False,
#     options={"temperature": 0}
# )

# print("Retrieved documents:", relevant_documents)
# print("Answer:", response.message.content)

import ollama
from p08_retrieval import search_documents

query = input("Customer:")
relevant_documents = search_documents(query, k=2)
context = "\n".join(relevant_documents)

response = ollama.chat(
    model="qwen3:4b",
    messages=[
        {
            "role": "system",
            "content": (
                "You are a cinema customer support assistant. "
                "Answer directly and concisely. "
                "Use only the provided context. "
                "Ask for clarification if information is missing."
            )
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion:\n{query}\n/no_think"
        } #en rajoutant /no_think, on rajoute une précaution. le think=false 
        # config dans le ollama.chat c'est un paramètre de la requête, ici 
        #le no_think c'est ajouté au prompt.
    ],
    think=False,
    options={
        "temperature": 0.3, #à chaque étape de génération, le LLM 
        #produit des logits zi (score brut associé par le modèle
        #à un token) associés aux différents tokens possibles.
        #La fonction softmax transforme les logits en probabilités. Le LLM
        #sélectionne alors le token selon la distribution de probabilités
        #des tokens qui en découle.
        #La température intervient dans la softmax. Plus la température
        #est faible, plus la distribution est concentrée autour des tokens
        #les plus probables est élevée. A température nulle, on sélectionne le token
        #le plus probable (greedy encoding). Le problème est que le modèle peut faire une reasoning loop.
        "num_predict": 512
        #on fixe le nombre de token max 
    }
)
print("Retrieved documents:", relevant_documents)
print("Answer:", response.message.content)