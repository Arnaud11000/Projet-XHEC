from langchain.tools import tool
from p15_advanced_retrieval import search_documents

K = 2 
THRESHOLD = 0.2
@tool #c'est le strict équivalent de faire def fonction puis
#fonction = tool(fonction)
def retrieve_documents(query: str):

    #la docstring est très importante: le LLM la lit pour savoir 
    #si c'est pertinent de l'utiliser dans son cas, et quels arguments
    #mettre dedans.
    
    """Search internal cinema documents for information about
    refund policy, ticket prices, loyalty programs,
    opening hours.

    Arguments: a string representing the question of the customer"""

    results = search_documents(query, k=K, threshold=THRESHOLD)

    return [result["content"] for result in results]

