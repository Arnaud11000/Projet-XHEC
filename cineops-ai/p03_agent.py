import ollama
import json

from p02_tools import get_booking, calculate_ticket_price

available_tools = {
    "get_booking": get_booking,
    "calculate_ticket_price": calculate_ticket_price
}

messages = [
    {
        "role": "system",
        "content": (
            "You are a customer support assistant "
            "for a cinema company. "
            "Use the available tools to answer questions."
        )
    },
    {
        "role": "user",
        "content": input("Customer: ")
    }
]

max_steps = 10
step = 0

while step < max_steps:
# Le but va être que le LLM appelle des tools, Python lui
# retourne les résultats qu'il veut, et la boucle va permettre
# de check si le LLM a bien tous les résultats dont il a besoin.
    step += 1

    # Appelle le LLM
    response = ollama.chat(
        model="qwen3:4b",
        messages=messages,
        tools=list(available_tools.values()),
        options={"temperature": 0},
        think=False
    )

    print("Step:", step)
    print("Duration:", response.total_duration / 1e9, "seconds")
    print("Generated tokens:", response.eval_count)
    print("Tokens/second:", response.eval_count / (response.eval_duration / 1e9))

    # On enregistre la réponse de "l'assistant" (le LLM)
    messages.append(response.message)

    # Si aucun tool n'est requis, tool_calls sera vide, et le "content" 
    # du response.message ne sera pas vide. On peut donc le print.
    if not response.message.tool_calls:
        print(response.message.content)
        break

    # tool_calls est une liste d'objets ToolCall. Un objet ToolCall c'est
    # {"function": {"name":"get_booking", "arguments":{booking_id:"BK-1042"}}
    for tool_call in response.message.tool_calls:

        function_name = tool_call.function.name
        arguments = tool_call.function.arguments

        print("Calling:", function_name)
        print("Arguments:", arguments)

        #Python fait le calcul demandé par le LLM, avec la fonction et l'argument
        #précis demandés par l'assitant
        result = available_tools[function_name](**arguments)

        messages.append({
            "role": "tool",
            "tool_name": function_name,
            "content": json.dumps(result)
        })

else:
    print("Maximum number of steps reached.")