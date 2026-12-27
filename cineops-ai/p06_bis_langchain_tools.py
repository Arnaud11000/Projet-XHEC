from langchain_core.tools import tool
from p02_tools import BOOKINGS, get_booking, calculate_ticket_price

get_booking = tool(get_booking)
calculate_ticket_price = tool(calculate_ticket_price)

#Avec "tool()", LangChain transforme automatiquement la fonction
#en un objet outil qui possède des attributs et des méthodes 
# supplémentaires, comme .name, .description. args....

#Le gros intérêt de LangChain, c'est de ne plus avoir les aller-retours 
#entre le LLM et Python. C'est toujours le Python qui exécute réellement
#la fonction (le LLM n'exécute jamais directement du code Python), mais 
#LangChain gère automatiquement l'aller-retour.