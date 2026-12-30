import json
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas import evaluate, EvaluationDataset
from ragas.metrics import (
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    Faithfulness,
    ResponseRelevancy
)
from ragas.run_config import RunConfig

with open("./data/evaluation_results_fullversion.json", mode="r", encoding="utf-8") as file:
    dataset = json.load(file)

llm_evaluator = LangchainLLMWrapper(
    ChatOllama(
        model="qwen3:8b",
        temperature=0,
        reasoning=False,
        format="json",
        num_ctx=8192
    )
)
embedding_evaluator = LangchainEmbeddingsWrapper(
    OllamaEmbeddings(
        model="embeddinggemma"
    )
)

metrics = [
    LLMContextPrecisionWithReference(),
    LLMContextRecall(),
    Faithfulness(),
    ResponseRelevancy()
]

scores = evaluate(
    dataset=EvaluationDataset.from_list(dataset),
    metrics=metrics,
    llm=llm_evaluator,
    embeddings=embedding_evaluator,
    run_config=RunConfig(
        max_workers=1,
        timeout=600
    )
)

df = scores.to_pandas()

df.to_csv("./data/ragas_scores_fullversion.csv", index=False)

metric_names = [
    metric.name for metric in metrics
]

print(df[metric_names].mean())

