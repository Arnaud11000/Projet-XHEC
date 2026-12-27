import json
from p12_agentic_rag import agent, SYSTEM_PROMPT


with open("./data/synthetic_dataset.json", mode="r", encoding="utf-8") as file:
    dataset=json.load(file) 
    #Actuellement, le fichier est au format JSON.
    #Sans faire json.load, on aurait dataset="[{"user_input":".."}]"
    #C'est une string, donc pas vraiment exploitable par Python !
    #Avec json.load, on a dataset=[{"user_input":"..."}]. Exploitable!

results = []

for test in dataset:

    query=test["user_input"]

    result = agent.invoke({
        "messages": [
            {"role":"system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query}
        ]
    },
    config={"recursion_limit": 15} #nombre maximal de super-step (=unité d'exécution 
    #dans langgraph, i.e l'exécution simultanée de tous les noeuds qui sont prêts à fonctionner à cet instant précis)

    )
     #à ce stade, le dictionnaire dans .invoke() est un dico Python,
       #mais il va être sérialisé (=converti) en JSON puis transmis en HTTP

       #invoke() retourne le state final de notre graphe, contenant
       #notamment l'historique des messages accumulés pendant son exécution
       #Entre HumanMessage, AIMessage (demande exécution d'une fonction),
       #ToolMessage (retourne la valeur obtenue en exécutant la fonction)
    response = result["messages"][-1].content

    retrieved_contexts = [
        message.content
        for message in result["messages"]
        if message.type == "tool"
        and message.name == "retrieve_documents"
    ]

    results.append({
        "user_input": query,
        "reference": test["reference"], #reference = réponse attendue
        "reference_contexts": test["reference_contexts"], # = passages des documents qui justifient cette réponse attendue
        "response": response,
        "retrieved_contexts": retrieved_contexts
    })

    print("Question:", query)
    print("Response:", response)
    print("-" * 50)


with open("evaluation_results.json", "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4, ensure_ascii=False)
#on sérialise results en un objet json qu'on va stocker en gardant
#les caractères spéciaux, indentation de 4