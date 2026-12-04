from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings

from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.testset import TestsetGenerator
from ragas.run_config import RunConfig


# Load source document

with open("data/cinema_policy.txt", "r", encoding="utf-8") as file:
    text = file.read()

documents = [
    Document(
        page_content=section.strip(),
        metadata={"source": "cinema_policy.txt"}
    )
    for section in text.split("#######")
    if section.strip()
]


# Configure local models

llm = ChatOllama(
    model="qwen3:4b",
    temperature=0.3,
    reasoning=False,
    num_ctx=8192
)

embeddings = OllamaEmbeddings(
    model="embeddinggemma"
)


# Ragas wrappers

generator_llm = LangchainLLMWrapper(llm)

generator_embeddings = LangchainEmbeddingsWrapper(
    embeddings
)


# Testset generation

generator = TestsetGenerator(
    llm=generator_llm,
    embedding_model=generator_embeddings
)

dataset = generator.generate_with_langchain_docs(
    documents,
    testset_size=10,
    run_config=RunConfig(
        max_workers=1,
        timeout=600,
        max_retries=2
    )
)


# Export dataset

df = dataset.to_pandas()

print(df.to_string())

df.to_json(
    "data/synthetic_dataset.json",
    orient="records",
    indent=4
)