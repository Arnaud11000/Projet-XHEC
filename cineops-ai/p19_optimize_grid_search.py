from p15_advanced_retrieval import search_documents
from p16_evaluation_dataset import test_cases
from itertools import product
from time import perf_counter

start_time = perf_counter()

k_values = [1, 2, 3, 4, 5]
threshold_values = [
    0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8
]

# Precompute retrieval results

cached_results = {}

for test in test_cases:

    query = test["query"]

    cached_results[query] = search_documents(
        query,
        k=max(k_values), # On récupère le nombre maximal de chunks envisagé
        #dans la grille afin de pouvoir tester toutes les valeurs de k sans relancer la recherche vectorielle.
        threshold=-1.0  # On utilise le seuil minimal de similarité cosinus 
        #afin de ne filtrer aucun des chunks récupérés et de pouvoir
        #tester ultérieurement tous les seuils en mémoire.
    )


# Evaluation function

def evaluate(k, threshold):

    successes = 0

    for test in test_cases:

        query = test["query"]
        expected = test["expected"]

        results = [
            result
            for result in cached_results[query][:k]
            if result["similarity"] >= threshold
        ]

        context = "\n".join(
            result["content"] for result in results
        )

        if expected is None:
            success = len(results) == 0

        else:
            success = (
                " ".join(expected.lower().split())
                in " ".join(context.lower().split())
            )

        successes += int(success)

    return successes / len(test_cases)


# Grid Search

experiments = []

for k, threshold in product(k_values, threshold_values):

    accuracy = evaluate(k, threshold)

    experiments.append({
        "k": k,
        "threshold": threshold,
        "accuracy": accuracy
    })

    print(
        f"k={k}, threshold={threshold}, "
        f"accuracy={accuracy:.2%}"
    )


# Ranking

experiments.sort(
    key=lambda x: x["accuracy"],
    reverse=True
)

print("\nTop 5 configurations:")

for experiment in experiments[:5]:
    print(experiment)

print("\nBest configuration:", experiments[0])

print("Execution time:", perf_counter() - start_time)

#c'est plus optimal d'un pdv computationnel maintenant.
#mais on a qu'un dataset de 7 observations, créées manuellement...
#déduire que telle combinaison d'hyperparam est optimale en
#l'évaluant sur un dataset de 7 observations, c'est absurde.
#il faut pouvoir générer automatiquement un dataset de questions
#et de réponses à partir de notre documentation. Quoi de mieux
#pour ça, que d'utiliser... un LLM !