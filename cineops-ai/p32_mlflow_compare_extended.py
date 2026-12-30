import mlflow
import json
import pandas as pd
import p15_bis_rag_tools as rag_tools
from p12_agentic_rag import agent, SYSTEM_PROMPT
from ragas import evaluate, EvaluationDataset
from ragas.run_config import RunConfig
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import (
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    Faithfulness,
    ResponseRelevancy
)
from tqdm import tqdm

with open("./data/validation_dataset.json", mode="r", encoding="utf-8") as file:
    dataset = json.load(file)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment(experiment_name="CineOps-AI-extended")

configurations = [
    {"k": 2, "threshold": 0.2},
    {"k": 2, "threshold": 0.3},
    {"k": 3, "threshold": 0.2},
    {"k": 3, "threshold": 0.3}
]

metrics = [
    LLMContextPrecisionWithReference(),
    LLMContextRecall(),
    Faithfulness(),
    ResponseRelevancy()
]

evaluator_llm = LangchainLLMWrapper(
    ChatOllama(
        model="qwen3:8b",
        temperature=0,
        format="json",
        reasoning=False,
        num_ctx=8192
    )
)

evaluator_embedding = LangchainEmbeddingsWrapper(
    OllamaEmbeddings(
        model="embeddinggemma"
    )
)

for config in configurations:

    with mlflow.start_run():

        mlflow.log_params(config)
        mlflow.log_params({
            "embedding_model": "embeddinggemma",
            "evaluator_model": "qwen3:8b"  
        })

        results = []

        rag_tools.K = config["k"]
        rag_tools.THRESHOLD = config["threshold"]

        for test in tqdm(dataset, desc="Running agent"): #tqdm: taqaddum, vient de l'arabe et ca veut dire "progression"
            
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

            retrieved_documents = []

            for message in result["messages"]:

                if message.type == "tool" and message.name == "retrieve_documents":
                    retrieved_documents.extend(json.loads(message.content))

            results.append({
                "user_input": test["user_input"],
                "reference": test["reference"],
                "reference_contexts": test["reference_contexts"],
                "response": response,
                "retrieved_contexts": retrieved_documents
            })

        scores = evaluate(
            dataset=EvaluationDataset.from_list(results),
            metrics=metrics,
            llm=evaluator_llm,
            embeddings=evaluator_embedding,
            run_config=RunConfig(
                max_workers=1,
                timeout=600
            )
        )

        df = scores.to_pandas()
        
        metric_names = [
            metric.name for metric in metrics
        ]

        mlflow.log_metrics(df[metric_names].mean().dropna().to_dict()) 

        mlflow.log_text(df.to_csv(index=False), "ragas_scores.csv")
            
        mlflow.log_dict(results, "evaluation_results.json")



