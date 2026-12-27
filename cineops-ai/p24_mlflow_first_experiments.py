import json
import mlflow
import nest_asyncio

import p15_bis_rag_tools as rag_tools

from p12_agentic_rag import agent, SYSTEM_PROMPT, llm
from langchain_ollama import ChatOllama, OllamaEmbeddings

from ragas import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig

from ragas.metrics import (
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    Faithfulness,
    ResponseRelevancy
)

nest_asyncio.apply()


# 1. MLflow initialization

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("CineOps-AI")


# 2. Load synthetic dataset

with open("data/synthetic_dataset.json", "r", encoding="utf-8") as file:
    dataset = json.load(file) #désérialise le contenu d'un JSON ouvert


# 3. Evaluator initialization

evaluator_llm = LangchainLLMWrapper(
    ChatOllama(
        model="qwen3:8b",
        temperature=0,
        reasoning=False,
        format="json",
        num_ctx=8192
    )
)

evaluator_embeddings = LangchainEmbeddingsWrapper(
    OllamaEmbeddings(model="embeddinggemma")
)


# 4. Hyperparameter configurations

configurations = [
    {"k": 2, "threshold": 0.2},
    {"k": 3, "threshold": 0.2}
]


# 5. Automated experiments

for config in configurations:

    with mlflow.start_run():

        mlflow.log_params(config) #enregistre plusieurs params en meme temps, sous forme de dico
        mlflow.log_param("agent_model", llm.model) #enregistre un seul param
        mlflow.log_param("evaluator_model", "qwen3:8b")

        rag_tools.K = config["k"]
        rag_tools.THRESHOLD = config["threshold"]

        results = []

        for test in dataset:

            query = test["user_input"]

            result = agent.invoke(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": query}
                    ]
                },
                config={"recursion_limit": 15}
            )

            response = result["messages"][-1].content

            retrieved_contexts = []

            for message in result["messages"]:

                if message.type == "tool" and message.name == "retrieve_documents": 
                    #message.name = nom de l'outil exécuté car le résultat de l'outil
                    #est enregistré dans un objet ToolMessage, qui contient type "bool",
                    #name "nom de l'outil exécuté", content "résultat retourné par l'outil"
                    retrieved_contexts.extend(
                        json.loads(message.content)
                    ) #désérialise une string contenant du json. Le "s" de loads c pour "string"
                      #json.loads retourne une liste de strings (1 seule string) représentant le message content.
                      #pour rajouter cet élément sans ajouter une liste imbriquée dans retrieved_contexts,
                      #on fait .extend et non pas .append
                      
            results.append({
                "user_input": query,
                "reference": test["reference"],
                "reference_contexts": test["reference_contexts"],
                "response": response,
                "retrieved_contexts": retrieved_contexts
            })


        # 6. Ragas evaluation

        metrics = [
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
            Faithfulness(),
            ResponseRelevancy()
        ]

        scores = evaluate(
            dataset=EvaluationDataset.from_list(results),
            metrics=metrics,
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
            run_config=RunConfig(max_workers=1, timeout=300)
        )

        df = scores.to_pandas()

        metric_names = [metric.name for metric in metrics]

        mlflow.log_metrics(
            df[metric_names].mean().dropna().to_dict()
        )

        mlflow.log_metrics({
            f"{name}_valid_count": int(df[name].count())
            for name in metric_names
        })

        mlflow.log_text(
            df.to_csv(index=False),
            "evaluation_scores.csv"
        )

        mlflow.log_dict(
            {"results": results},
            "evaluation_results.json"
        )

        print(config)
        print(scores)