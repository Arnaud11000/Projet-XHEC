from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings

from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.testset import TestsetGenerator
from ragas.run_config import RunConfig

import nest_asyncio

nest_asyncio.apply()

#Asyncio: permet de gérer plusieurs requêtes HTTP de manière 
#asynchrone, i.e permet de gérer plusieurs tâches simultanément
#sans attendre que chacune soit terminée pour commencer la suivante.

#Python envoie une requêtes HTTP à Ollama, puis notre GPU fait
#l'inférence. Python attend donc les bras croisés en attendant
#la réponse du LLM. Grâce à asyncio, il peut envoyer d'autres
#requêtes pendant ce temps.


# Load source document

with open("data/cinema_policy.txt", "r", encoding="utf-8") as file:
    text = file.read()

#RAGAS attend une liste d'objets Document de LangChain,
#pas une simple liste de strings
#On ne reprend pas les chunks stockés dans ChromaDB, car on veut
#que les datasets qu'on va générer soient indépendants de la 
#stratégie de chunking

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
    model="qwen3:8b",
    temperature=0.3,
    reasoning=False,
    format="json",
    num_ctx=8192
)

embeddings = OllamaEmbeddings(
    model="embeddinggemma"
)


# Ragas wrappers
#Un wrapper, c'est une couche logicielle qui encapsule un objet
#existant pour le rendre compatible avec une autre bibliothèque

generator_llm = LangchainLLMWrapper(llm)

generator_embeddings = LangchainEmbeddingsWrapper(
    embeddings
)


# Testset generation : le but est de créer ici 10 couples de
# question / réponse attendue. RAGAS peut générer plusieurs types
# de questions: 
# 1) Single-Hop (exploiter un seul passage documentaire,
# par exemple combien coûte un ticket). 
# 2) Multi-Hop specific (combiner plusieurs passages partageant des
# concepts, par exemple : Can a student combine their discount with
# a loyalty pass)
# 3) Multi-Hop abstract (combiner plusieurs passages autour de thèmes
# communs pour répondre à une question plus générale, What are the 
#different ways to save money at the cinema?)
#Le modèle d'embedding permet les Multi-Hop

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

#on a besoin de rapidfuzz: bibliothèque Python qui compose des chaînes
#de caractères (fuzzy (=vague, flou) string matching).
#complémentaire avec l'embedding: en plus d'utiliser CosineSimilarity
#, RAGAS utilise OverlapScore, de RapidFuzz, pour identifier 
#des termes ortographiquement communs entre différents passages. Exemple de textes 
#proches: Premium Pass et Premium pass

#Création d'un Knowledge Graph: les noeuds sont les documents/chunks,
#les edges sont les relations entre les noeuds 
# (similarité cosinus, OverlapScore)
#Ragas construit d'abord ce KG, puis l'exploite pour générer les
#couples question-réponse.
#Les single-hop questions sont générées à partir d'un seul noeud
#Les multi-hop questions sont générées à partir d'une combinaison
#de plusieurs noeuds reliés entre eux, avec forte simcos ou overlapscore


#Chacune des étapes du RAGAS:

#1 ENRICHISSEMENT DES NOEUDS
#SummaryExtractor (résumé des noeuds), CustomNodeFilter (contenu
#suffisamment intéressant ?), EmbeddingExtractor, ThemesExtractor,..

#2 CONSTRUCTION DES RELATIONS DU KNOWLEDGE GRAPH
#CosineSimilarityBuilder, OverlapScoreBuilder

#3 GENERATION DU DATASET SYNTHETIQUE
#Ici, ca génère des personas (profils fictifs d'utilisateurs),
# des scenarios (sélectionne des noeuds et personas pour définir 
# des situations spécifiques), et des samples (LLM rédige q/a)

#Exemple de résultat final:
    #Persona: étudiant
    #Question single-hop: how much does a student ticket cost
    #Réponses attendue: 10 euros
    #Question multi-hop: is a loyaly pass cheaper than a student ticket
    #Réponse attendue: yes, 7euros instead of 10

#Le but: ne pas simplement demander à un LLM d'inventer 10 questions
#au hasard, mais de générer un dataset diversifié, structuré,
#ancré dans les documents, pour mieux évaluer le RAG.

