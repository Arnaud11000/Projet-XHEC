import mlflow
import pandas as pd
#from p29_evaluate_dataset_extended import metric_names
#surtout pas faire ça: ca va relancer l'intégralité du fichier p29,
#même si on définit metric_names avant le scores=evaluate(...)
#pour éviter ça, on aurait dû mettre if __name__="__main__": puis ensuite
#scores =....
#Ctrl + C pour arrêter l'exécution du Terminal !

#with open("./data/ragas_scores_fullversion.csv", mode="r", encoding="utf-8") as file:
 #   df = file.read() 
 # #ca retourne une string, or on veut un dataframe !

df = pd.read_csv("./data/ragas_scores_fullversion.csv")

metric_names = [
    "llm_context_precision_with_reference",
    "context_recall",
    "faithfulness",
    "answer_relevancy"
]

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("CineOps-AI-extended")

with mlflow.start_run(run_name="baseline"):

    mlflow.log_params({
        "k": 2,
        "threshold": 0.2,
        "embedding_model": "embeddinggemma",
        "evaluator_model": "qwen3:8b"
    })

    mlflow.log_metrics(
        df[metric_names].mean().dropna().to_dict()
    )

    mlflow.log_artifact("./data/ragas_scores_fullversion.csv")
    mlflow.log_artifact("./data/synthetic_dataset_fullversion.json")
    mlflow.log_artifact("./data/evaluation_results_fullversion.json")