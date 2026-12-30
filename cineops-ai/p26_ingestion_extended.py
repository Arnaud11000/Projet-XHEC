import ollama
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

with open("data/cinema_policy_fullversion.txt", "r", encoding="utf-8") as file:
    document = file.read()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=100
)

chunks = splitter.split_text(document)

response = ollama.embed(
    model="embeddinggemma",
    input=chunks
)

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="cinema_policy_fullversion",
    embedding_function=None,
    configuration={"hnsw": {"space": "cosine"}}
)

ids = [f"chunk_{i}" for i in range(len(chunks))]

metadatas = [
    {
        "source": "cinema_policy_fullversion.txt",
        "chunk_index": i
    }
    for i in range(len(chunks))
]

collection.upsert(
    ids=ids,
    documents=chunks,
    embeddings=response.embeddings,
    metadatas=metadatas
)

print("Indexed chunks:", collection.count())
