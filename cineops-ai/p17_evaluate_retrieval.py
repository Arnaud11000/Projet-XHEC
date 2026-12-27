from p15_advanced_retrieval import search_documents
from p16_evaluation_dataset import test_cases

successes = 0

for test in test_cases :

    query = test["query"]
    expected = test["expected"]

    results = search_documents(
        query,
        k=3,
        threshold=0.5
    )

    context = "\n".join(result["content"] for result in results)

    if expected is None:
        success = len(results) == 0

    else:
        success = expected.lower() in context.lower()
    
    successes += int(success)

    print("Question:", query)
    print("Context:", repr(context))
    print("Expected:", expected)
    print("Success:", success)
    print("-" * 50)

accuracy = successes / len(test_cases)

print("Retrieval success rate:", accuracy)

#On observe une accuracy de 71.5%, qui va nous servir de baseline.
#Les erreurs observées sont sur "Can I get my money back?" (retourne
#le titre de la section, et pas l'info en elle-même), et sur "Does
#the cinema have a swimming pool?", où il retourne le titre de la 
#section information

