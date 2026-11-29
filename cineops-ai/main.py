import ollama
from schemas import CustomerRequest

SYSTEM_PROMPT = (
    "You are a customer support assistant for a cinema company. "
    "Extract structured information from customer requests. "
    "Never invent a booking ID. Use null if none is provided."
)

user_input = input("Customer: ")

response = ollama.chat(
    model="qwen3:4b",
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input}
    ],
    format=CustomerRequest.model_json_schema(),
    options={"temperature": 0}
)

# 4. Validate and convert the JSON into a Python object
request = CustomerRequest.model_validate_json(
    response.message.content
)

# 5. Display the extracted information
print("Intent:", request.intent)
print("Booking ID:", request.booking_id)
print("Reason:", request.reason)