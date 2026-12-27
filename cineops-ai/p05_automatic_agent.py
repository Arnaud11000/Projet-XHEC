from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from p06_bis_langchain_tools import get_booking, calculate_ticket_price

llm = ChatOllama(
    model="qwen3:4b",
    temperature=0,
    reasoning=False
)

agent = create_agent(
    model=llm, #pour créer l'agent, il doit se baser sur un objet compatible avec son interface, donc le llm doit etre un ChatOllama, pas ollama.chat
    tools=[get_booking, calculate_ticket_price],
    system_prompt=(
        "You are a customer support assistant for a cinema company. "
        "Use the available tools to answer customer questions."
    )
)

response = agent.invoke({
    "messages": [
        {"role": "user", "content": input("Customer: ")}
    ]
})

print(response["messages"][-1].content)
#response["messages"] contient tout l'historique des messages générés 
#pendant l'exécution de l'agent.[-1] permet de récupérer le dernier message, i.e la
#réponse finale de l'agent.
for message in response["messages"]:
    print(type(message).__name__) #On a HumanMessage, AIMessage, ToolMessage...
    print(message)
    print("-" * 50)

#L'user prompt quelque chose à l'agent. L'agent, qui est 
#un outil python, gère à la fois les fonctions Python, et le ChatOllama,
#qui lui gère la communication entre le Serveur Ollama et Python, par échange
#HTTP de JSON. C'est le serveur qui va convoquer le modèle gwen3:4b l'inférence sur mon GPU