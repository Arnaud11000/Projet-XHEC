# Avant le binding tools

# from langchain_ollama import ChatOllama

# llm = ChatOllama(
#     model="qwen3:4b",
#     temperature=0,
#     reasoning=False
# )

# messages = [
#     ("system", "You are an AI assistant for a cinema company."),
#     ("human", "Recommend three science-fiction movies.")
# ]

# response = llm.invoke(messages)

# print(response.content)


from langchain_ollama import ChatOllama
from p06_bis_langchain_tools import get_booking, calculate_ticket_price

llm = ChatOllama(
    model="qwen3:4b",
    temperature=0,
    reasoning=False
)

tools = [get_booking, calculate_ticket_price]

llm_with_tools = llm.bind_tools(tools)

messages = [
    ("system", "You are a customer support assistant for a cinema."),
    ("human", "How much did I pay for booking BK-1042?")
]

response = llm_with_tools.invoke(messages)

#.invoke permet de déclencher l'exécution d'un objet LangChain en lui fournissant des
#données d'entrée.
print(response.tool_calls)

#Que ce soit avec la bibliothèque Ollama ou LangChain, Python envoie une requête HTTP au même serveur Ollama, 
#avec le même modèle, les mêmes messages et les mêmes descriptions des outils. 
#Le LLM sélectionne une fonction, renvoie son nom et ses arguments, mais la fonction n'est pas exécutée.