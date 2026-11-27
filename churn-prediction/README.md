L'unité statistique est initialement les logs, on la fait devenir le couple (i,t) = (utilisateur, date de coupure)

On crée artificiellement une situation de prédiction à partir des données historiques du train, car on nous demande de prédire dans le test si l'user va churn entre le 20 et 30 novembre, mais dans le train on a des données que jusqu'au 20.

Dates de coupure admissibles ? 
-t < date de churn de i
-borne inf : 8 octobre si on veut 7 jours d'historique
-borne sup : 10 novembre, on a besoin de 10 jours d'observations pour déterminer la target
-pour une date de coupure le 15 novembre, on saura pas si l'user churn entre le 20 et 25 novembre : problème de censure à droite. Pour une date de coupure entre le 10 et le 20, conserver uniquement les utilisateurs qui churnent effectivement avant le 20 introduirait un biais de selection: le choix de nos observations dépendant de la variable target, c'est un crime statistique.
Pour un premier modèle de classification classique, nous nous limiterons donc aux dates de coupure pour lesquelles la totalité de la fenêtre de prédiction est observable. On doit donc se limiter aux (i,t) avec t < 10 novembre.

Construire la target:
Pour chaque observation (couple admissible (i,t)), on définit la target \[
Y_{i,t}=
\mathbb{1}_{\{t<T_i^{churn}\leq t+10\}}
\]

Choisir la fréquence des coupures:
Si on a des coupures quotidiennes, forte corrélation entre les observations, et certains users prendront plus de place dans la loss car plus d'observations. Pas forcément un problème.

Feature engineering:
L'enjeu est de condenser plusieurs centaines d'évènements par utilisateur en un vecteur de dimension fixe, tout en conservant un maximum d'information.
Tenure(i,t) = t - Registration(i)
Level(i,t) = 0 si l'user i, à la date t, a un forfait free, 1 sinon. Si level est à 0, plus de chance de churn. 
Activity(i,t) = t - LastActivity(i)
Page(i,t) = OneHotEncoding de la dernière page sur laquelle était l'user i, avant la date t. Thumbs down, cancel, downgrade sont des signes forts.
On peut en déduire un 
Dislike Rate(i,t)
=N_Thumbs Down/N_NextSong

ItemInLastSession(i,t) = nombre d'actions effectuées par l'user i lors des 7 derniers jours avant la date t. 
Time(i,t) = temps passé les 7 derniers jours. Moyenne ? non on perd trop d'info

X_{i,t}^{variation}= (A_{i,[t-7,t]}/A_{i,[t-14,t-7]}+epsilon)-1. Le but est de trouver une rupture dans le comportement du user.

-Exploiter plusieurs échelles temporelles: construire une meme feature sur plusieurs horizons

-