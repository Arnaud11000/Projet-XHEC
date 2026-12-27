#Passons d'un choix arbitraire des hyperparamètres (chunk_size,
#chunk_overlap, k, threshold) à un choix issu d'une démarche
#d'optimisation quantitative.

from p15_advanced_retrieval import search_documents
from p16_evaluation_dataset import test_cases
from itertools import product 
#product permet de faire le produit cartésien entre 2 listes !
#itertools, biblio standard python, donnant des outils efficaces
#pour travailler sur des itérateurs (liste, tuples..) sans créer de
#nouvelles listes en mémoire.

def evaluate(k, threshold):

    successes = 0

    for test in test_cases:

        query = test["query"]
        expected = test["expected"]

        results = search_documents(
            query,
            k=k,
            threshold=threshold
        )

        context = "\n".join(
            result["content"] for result in results
        )

        if expected is None:
            success = len(results) == 0

        else:
            success = (
                " ".join(expected.lower().split())
                in " ".join(context.lower().split()) 
            ) #.lower() met tout en minuscule, .split() crée une liste
            # des strings indépendamment des espaces etc, et " ".join()
            #lie ces mots ensembles avec un espace à chaque fois. #le but
            #de .split() c'est d'éviter le cas où context et expected
            #contiennent la même info, mais que l'un ait un retour à la ligne
            #et l'autre non, au quel cas un faux négatif serait retourné.

        successes += int(success)

    return successes / len(test_cases)


# Hyperparameter grid

k_values = [1, 2, 3, 4, 5]

threshold_values = [
    0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8
]

experiments = []


# Grid Search

for k, threshold in product(k_values, threshold_values):

    accuracy = evaluate(k, threshold)

    experiments.append({
        "k": k,
        "threshold": threshold,
        "accuracy": accuracy
    })

    print(
        f"k={k}, threshold={threshold}, "
        f"accuracy={accuracy:.2%}" #comme :.2f mais avec des %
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

#Ce qui est pas ouf avec cette méthode, c'est qu'elle pas opti
#d'un pdv computationnel. On fait 245 computations: la fonction
#evaluate embed chacune des 7 queries de notre dataset, pour
#retourner l'accuracy pour la combinaison de k et threshold. Manque
#plus que de faire ça pour les 34 autres combinaisons (k, threshold)...

