from advanced_retrieval import search_documents
from evaluation_dataset import test_cases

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