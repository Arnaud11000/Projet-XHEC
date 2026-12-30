import json
from collections import Counter

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.documents import Document

from ragas.testset import TestsetGenerator
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig


# 1. Document loading

with open("data/cinema_policy_fullversion.txt", "r", encoding="utf-8") as file:
    text = file.read()

documents = [
    Document(
        page_content=section.strip(),
        metadata={"source": "cinema_policy_fullversion.txt"}
    )
    for section in text.split("#######")
    if section.strip()
]


# 2. Models initialization

generator_llm = LangchainLLMWrapper(
    ChatOllama(
        model="qwen3:8b",
        temperature=0,
        num_ctx=8192,
        format="json",
        reasoning=False
    )
)

generator_embeddings = LangchainEmbeddingsWrapper(
    OllamaEmbeddings(
        model="embeddinggemma"
    )
)


# 3. Testset generator

generator = TestsetGenerator(
    llm=generator_llm,
    embedding_model=generator_embeddings
)


# 4. Synthetic dataset generation

dataset = generator.generate_with_langchain_docs(
    documents=documents,
    testset_size=120,
    run_config=RunConfig(
        max_workers=1,
        timeout=600
    )
).to_list()


# 5. Dataset export

with open("data/synthetic_dataset_fullversion.json", "w", encoding="utf-8") as file:
    json.dump(
        dataset,
        file,
        indent=4,
        ensure_ascii=False
    )


# 6. Dataset analysis

print("Dataset size:", len(dataset))

distribution = Counter(
    test["synthesizer_name"] for test in dataset
)

#Counter permet de comptabiliser les occurences de chaque élément
#d'un ensemble. Ici, on aura par exemple:
#{
# "single_hop" : 60,
# "multi_hop_abstract" : 30,
# "multi_hop_specific" : 30
#}

print("Question distribution:", distribution)