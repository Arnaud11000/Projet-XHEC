#on pip install mlflow. En faisant pip install, pip télécharge
#le package demandé depuis PyPI (Python Package Index), et l'installe
#dans l'environnement python actif.

#MLFlow: plateforme opensource permettant de gérer le cycle de vie
#des modèles de ML: expérimentation, évaluation, versioning, 
#déploiement, monitoring.
#Elle contient: une bibliothèque Python, un système de stockage,
#une interface web pour visualiser et comparer les expérimentations
#sans avoir à programmer tes propres graphiques)


#A chaque expérimentation, on va enregistrer:
#1) les hyperparams (chunk_size, chunk_overlap, temperature, k, 
#threshold)
#2) les modèles utilisés
#3) les 4 métriques RAGAS
#4) les fichiers des résultats
#5) la latence et consommation de tokens

import mlflow
import pandas as pd

mlflow.set_tracking_uri("sqlite:///mlflow.db") 
#uri: uniform resource identifier: un URL est un type d'URI.
#la méthode .set_tracking_uri indique à MLFlow où enregistrer les
#résultats de nos expérimentations

#avec PostegreSQL: Python envoie une requête SQL à un serveur
#indépendant, qui accède à la base de données
#avec SQLite, on supprime l'intermédiaire qu'est le serveur,
#et PYthon utilise une bibliothèque qui exécute elle-même les
#requêtes SQL sur le fichier mlflow.db. Cette bibliothèque
#est sqlite3, native à Python.

mlflow.set_experiment("CineOps-AI")
#On crée/sélectionne une expérimentation, dans laquelle on 
#regroupera nos runs (=essais)

df = pd.read_csv("./data/rag_evaluation_scores.csv")

metrics = [
    "llm_context_precision_with_reference",
    "context_recall",
    "faithfulness",
    "answer_relevancy"
]

with mlflow.start_run(run_name="baseline"):
#on démarre une nouvelle run qui s'appelle baseline.
#toutes les informations à l'intérieur du bloc seront associées à
#cet essai. Ce run se fermera à la fin du bloc automatiquement, grâce
#à "with"

    mlflow.log_params({
        "k": 2,
        "threshold": 0.2,
        "embedding_model": "embeddinggemma",
        "evaluator_model": "qwen3:8b"
    })

    mlflow.log_metrics(
        df[metrics].mean().to_dict()
    ) #log metrics attend un dictionnaire de type nom-métrique:valeur
      #on passe donc d'un df pandas à un dictionnaire

    mlflow.log_artifact("./data/rag_evaluation_scores.csv")
    #Pour enregistrer une copie du fichier et l'associe au run en cours
    mlflow.log_artifact("./data/evaluation_results.json")


#Pour accéder à l'interface MLflow, il faut taper dans le Terminal:
#mlflow ui --backend-store-ui sqlite:///mlflow.db
#mflow: appelle le programme MLflow installé dans mon environnementP
#ui: User Interface: démarre un serveur web local pour visualiser les xp
#--backend-store-ui: indique au serveur où chercher les données dxp
#sqlite:///mlflow.db désigne la bd SQLite stockée sur ton disque

#pk réécrire que c'est dans sqlite:///mlflow.db qu'il faut aller 
#afficher l'UI, alors qu'on l'a déjà indiqué dans Python? 
#Car c'est 2 processus différents.

#puis ouvrir dans le navigateur: http://localhost:5000

#Chaîne de communication:
#Navigateur -> requête HTTP -> serveur MLFlow -> PYthon -> sqlite3
#-> fichier mlflow.db