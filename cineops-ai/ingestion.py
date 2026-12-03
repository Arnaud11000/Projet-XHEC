import ollama
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Document loading
with open("data/cinema_policy.txt", "r", encoding="utf-8") as file:
    document = file.read()

# 2. Chunking
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

chunks = splitter.split_text(document)

# 3. Batch embedding
response = ollama.embed(
    model="embeddinggemma",
    input=chunks
)

# 4. Database connection
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="cinema_policies",
    embedding_function=None,
    configuration={"hnsw": {"space": "cosine"}}
)

# 5. IDs and metadata
ids = [f"chunk_{i}" for i in range(len(chunks))]

metadatas = [
    {
        "source": "cinema_policy.txt",
        "chunk_index": i
    }
    for i in range(len(chunks))
]

#métadonnées permettent de savoir de quel fichier provient chaque chunk
#et sa position dans le document original. Ca permet de tracer les
#sources, filtrer les recherches, citer les sources...

# 6. Storage
collection.upsert(
    ids=ids,
    documents=chunks,
    embeddings=response.embeddings,
    metadatas=metadatas
)

print("Indexed chunks:", collection.count())
