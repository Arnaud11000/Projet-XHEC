from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition

from p06_bis_langchain_tools import get_booking, calculate_ticket_price


# 1. On configure le LLM
llm = ChatOllama(
    model="qwen3:4b",
    temperature=0,
    reasoning=False
)

tools = [get_booking, calculate_ticket_price]

llm_with_tools = llm.bind_tools(tools)


# 2. On définit le model node. Il n'y en a qu'un, mais peut
# être exécuté plusieurs fois.

def call_model(state: MessagesState):

    response = llm_with_tools.invoke(state["messages"])

    return {"messages": [response]}

# MessagesState représente l'historique des messages partagé
# entre tous les noeuds du graphe. Le model node lit l'historique complet,
# le transmet au LLM via invoke(), et ajoute la réponse du LLM au state.
# Tool Node s'en sert aussi: il lit le dernier message du State pour
# récupérer les fonctions demandées, arguments, et exécute les fonctions,
# et ajoue le résultat au State

# 3. On créée le graphe.
builder = StateGraph(MessagesState)
# On définit les règles de gestion de la mémoire commune: avec MessagesState,
# LangGraph sait que le State (qui est un dictionnaire python) contient
# la clé "messages", qui permet d'accéder à la valeur qui est la liste d'historique
# des messages.
# Lorsqu'un noeud retourne de nouveaux messages, LangGraph les ajoute
# à l'historique existant, au State.

# 4. On ajoute effectivement les nodes.
builder.add_node("model", call_model)
builder.add_node("tools", ToolNode(tools))


# 5. Ajout des edges.
builder.add_edge(START, "model")
# On indique que le premier noeud exécuté au démarrage du graphe
# c'est "model".
builder.add_conditional_edges(
    "model",
    tools_condition
)
#tools_condition est une fonction de LangGraph qui inspecte le dernier message
#du State. Si vide -> aller vers le noeud "END". Sinon, aller vers
#le noeud "tools"

builder.add_edge("tools", "model")
#On crée le chemin retour : après exec du Tool Node, on revient toujours
#vers le Model Node. La boucle s'arrête seulement quand le LLM ne demande
#plus l'exécution d'un outil.

# 6. On compile le graph : on vérifie sa cohérence (noeuds, arêtes,..) et 
# on le transforme en objet exécutable 
agent = builder.compile()


# 7. Exécute l'agent.
response = agent.invoke({
    "messages": [
        {
            "role": "system",
            "content": "You are a customer support assistant for a cinema."
        },
        {
            "role": "user",
            "content": input("Customer: ")
        }
    ]
})

print(response["messages"][-1].content)