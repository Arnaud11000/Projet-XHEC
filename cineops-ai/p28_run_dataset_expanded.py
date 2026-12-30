from p12_agentic_rag import agent, SYSTEM_PROMPT
import json

results = []

with open("./data/synthetic_dataset_fullversion.json", mode="r", encoding="utf-8") as file:
    dataset = json.load(file)

for test in dataset:

    query = test["user_input"]

    result = agent.invoke(
        {"messages" : [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query}
        ]
    },
    config={"recursion_limit": 15}
    )

    response = result["messages"][-1].content

    retrieved_documents = []

    for message in result["messages"]:

        if message.type == "tool" and message.name == "retrieve_documents":

            retrieved_documents.extend(json.loads(message.content))

    results.append(
        {
            "user_input": query,
            "reference": test["reference"],
            "reference_contexts": test["reference_contexts"],
            "response": response,
            "retrieved_contexts": retrieved_documents
        }
    )

with open("./data/evaluation_results_fullversion.json", mode="w", encoding="utf-8") as file:
    json.dump(results, file, indent=4, ensure_ascii=False)
