#LLM AS A JUDGE !!!

import json
import nest_asyncio

from langchain_ollama import ChatOllama, OllamaEmbeddings

from ragas import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

from ragas.metrics import (
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    Faithfulness,
    ResponseRelevancy
)

from ragas.run_config import RunConfig

nest_asyncio.apply()


# 1. Load evaluation dataset

with open("./data/evaluation_results.json", "r", encoding="utf-8") as file:
    results = json.load(file)

dataset = EvaluationDataset.from_list(results)
#Convertit notre liste de dictionnaires en un dataset compatible
#avec RAGAS.

# 2. Define evaluator models

llm = ChatOllama(
    model="qwen3:8b",
    temperature=0,
    reasoning=False,
    format="json",
    num_ctx=8192
)

embedding_model = OllamaEmbeddings(
    model="embeddinggemma"
) #l'embedding va être nécessaire pour calculer l'Answer Relevancy.
#Le LLM évaluateur génère 3 questions auxquelles la réponse du LLM
#pourrait correspondre. EmbeddingGemma vectorise ces 3 questions,
#ainsi que la question originale. 
#RAGAS calcule enfin la similarité cosinus moyenne entre ces vecteurs

evaluator_llm = LangchainLLMWrapper(llm)

evaluator_embeddings = LangchainEmbeddingsWrapper(
    embedding_model
)


# 3. Define metrics

metrics = [
    LLMContextPrecisionWithReference(),
    LLMContextRecall(),
    Faithfulness(),
    ResponseRelevancy()
]


# 4. Evaluate

scores = evaluate(
    dataset=dataset,
    metrics=metrics,
    llm=evaluator_llm,
    embeddings=evaluator_embeddings,
    run_config=RunConfig(
        max_workers=1,
        timeout=300
    )
) #RunConfig limite le nombre de requêtes simultanées dans notre GPU
#local. Ce n'est pas contradictoire avec nest_asyncio, qui permet de
#réutiliser la boucle asynchrone de Python sans rencontrer une erreur
#Event loop is closed (survient quand une tâche essaie d'utiliser une
#boucle déjà fermée)

print(scores)


# 5. Export detailed results

df = scores.to_pandas()

df.to_csv(
    "./data/rag_evaluation_scores.csv",
    index=False
)