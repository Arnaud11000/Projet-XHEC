import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")

runs = mlflow.search_runs(
    experiment_names="CineOps-AI-extended",
    filter_string="attributes.status = 'FINISHED'"
)

runs["global_score"] = (
    0.40 * runs["metrics.faithfulness"]
    + 0.25 * runs["metrics.context_recall"]
    + 0.15 * runs["metrics.llm_context_precision_with_reference"]
    + 0.20 * runs["metrics.answer_relevancy"]
)

runs = runs.sort_values("global_score", reverse=True)

best_run = runs.iloc[0]

best_config = {
    "k": int(best_run["params.k"]),
    "threshold": float(best_run["params.threshold"])
}

print ("Best configuration is", best_config)