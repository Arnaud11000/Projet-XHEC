import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")

runs = mlflow.search_runs(
    experiment_names=["CineOps-AI"],
    filter_string="attributes.status='FINISHED'" #on suit la documentation de l'API MLFlow
)
#ceci est un Pandas DataFrame

columns = [
    "experiment_id", "metrics.context_recall", 
    "metrics.faithfulness", "metrics.llm_context_precision_with_reference",
    "metrics.answer_relevancy", "params.threshold", "params.k"]

print (runs[columns])

#pour exec un fichier Python depuis le terminal IPYTHON
#c'est %run (nom du fichier.py)
#pour exec un fichier Python depuis le termina PYTHON
#c'est exec(open("nom du fichier.py").read())