

# Ci-dessous, c'est le code incomplet. Python envoie la question 
# et les outils disponibles, le LLM sélectionne get_booking,
#le LLM identifie l'argument à mettre dans la fonction get_booking.


#  import ollama
#  from tools import get_booking
# 
#  response = ollama.chat(
#     model="qwen3:4b",
#     messages=[
#         {
#             "role": "system",
#             "content": "You are a customer support assistant for a cinema company"
#         },
#         {
#             "role": "user",
#             "content": "How much did I pay for booking BK-1042?"
#         }
#     ],
#     tools=[get_booking],
#     options={"temperature": 0}
# )
# print(response.message), print (response.message.get_tools())


#CODE COMPLET : 

import ollama
import json
from p02_tools import get_booking

messages = [
    {
        "role": "system",
        "content": "You are a customer support assistant for a cinema company."
    },
    {
        "role": "user",
        "content": "How much did I pay for booking BK-1042?"
    }
]

# 1. Premier call LLM: selection du tool et de l'argument
response = ollama.chat(
    model="qwen3:4b",
    messages=messages,
    tools=[get_booking],
    options={"temperature": 0}
)

# 2. Enregistre le message du LLM, ca rajoute {"role": "assistant",
# "content":"", "thinking": "Okay, ...", 
# tool_calls=[function.name, function.arguments...]}
messages.append(response.message)

# 3. Execute les tools requis
for tool_call in response.message.tool_calls or []:

    function_name = tool_call.function.name
    arguments = tool_call.function.arguments

    if function_name == "get_booking":

        result = get_booking(**arguments)

        # 4. Rajoute les résultats du tool dans la conversation.
        #arguments={'booking_id': 'BK-1042'}
        # "**" signifie que Python prend chaque clé du dictionnaire comme nom du paramètre
        # et chaque valeurs du dictionnaire comme valeur du paramètre. Ici, bookind_id="BK-1042" 
        messages.append({
            "role": "tool",
            "tool_name": function_name,
            "content": json.dumps(result)
        })
        #json.dumps() transforme l'input result, qui est un dictionnaire, en string json.


# 5. Second LLM call: rédiger la réponse finale
final_response = ollama.chat(
    model="qwen3:4b",
    messages=messages,
    options={"temperature": 0}
)

print(final_response.message.content)
