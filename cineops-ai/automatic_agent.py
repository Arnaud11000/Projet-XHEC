from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain_tools import get_booking, calculate_ticket_price

llm = ChatOllama(
    model="qwen3:4b",
    temperature=0,
    reasoning=False
)

agent = create_agent(
    model=llm,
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

for message in response["messages"]:
    print(type(message).__name__)
    print(message)
    print("-" * 50)