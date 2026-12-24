#Avec un RAG tout seul, l'user pose une question, la question est
#vectorisée, le RAG cherche les documents les plus proches, 
#transmet les docs et la question au LLM, qui sort une réponse à
#la lumière du contexte qui lui est donné. Donc la recherche
#documentaire est imposée par la question du client, le LLM n'a pas
#son mot à dire.


#Ici, avec un agentic_rag, le LLM va lui même faire les query 
#pour lesquelles le RAG donnera les documents les plurs proches.
#Pour cela, on reprend notre LangGraph, et on intègre le RAG comme
#un enième tools !

from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_tools import get_booking, calculate_ticket_price
from rag_tools import retrieve_documents


llm = ChatOllama(
    model="qwen3:4b",
    temperature=0.3,
    reasoning=False, 
    num_predict=2048 #Limite par appel du Model Node. Si trop
    #restrictif, le modèle peut ne pas sortir de réponse finale.
)

tools = [
    get_booking,
    calculate_ticket_price,
    retrieve_documents
]

llm_with_tools = llm.bind_tools(tools)


def call_model(state: MessagesState):
    response = llm_with_tools.invoke(state["messages"])
    #state c'est la mémoire globale du graphe, state["messages"]
    #ce sont les msg enregistrés.
    return {"messages": [response]}

builder = StateGraph(MessagesState)

builder.add_node("model", call_model)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "model")
builder.add_conditional_edges("model", tools_condition)
builder.add_edge("tools", "model")

agent = builder.compile()


response = agent.invoke(
    {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a cinema customer support assistant. "
                    "Use document retrieval for company policies. "
                    "Use booking tools for booking information. "
                    "Use calculation tools when needed. "
                    "Do not invent missing information. "
                    "Answer the customer directly and concisely."
                )
            },
            {
                "role": "user",
                "content": input("Customer: ")
            }
        ]
    },
    config={"recursion_limit": 15}
)

print(response["messages"][-1].content)