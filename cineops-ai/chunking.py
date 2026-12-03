from langchain_text_splitters import RecursiveCharacterTextSplitter

with open("data/cinema_policy.txt", "r", encoding="utf-8") as file:
    document = file.read()

#open(), fonction native Python pour ouvrir un fichier. 
# "r": mode read, indique qu'on veut juste lire le fichier sans le modifier.
# "utf-8": précise l'encodage pour bien interpréter les caractères,
#notamment les accents.
#pk faire with open("...") as file au lieu de file=open("...")?
#With permet de fermer automatiquement le fichier après son utilisation.

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300, #taille maximale de 300 caractères par chunk
    chunk_overlap=50 #chevauchement entre 2 passages successifs, pour
    #éviter de perdre du contexte lors du découpage.
)

#On utilise RecursiveCharacterTextSplitter car on privilégie les
#séparations naturelles du texte, comme les paragraphes, retours
#à la ligne, espaces...
#La récursivité tient dans le fait que l'algo applique successivement
#des séparateurs de plus en plus fins lorsqu'un morceau de texte est
#trop volumineux. D'abord il découpe par paragraphes (\n\n), puis 
#retours à la ligne (\n), puis espaces (" "), puis caractère ("")
chunks : list[str] = splitter.split_text(document)

for i, chunk in enumerate(chunks):
    print(f"Chunk {i + 1}:")
    print(chunk)
    print("-" * 50)

print("Number of chunks:", len(chunks))