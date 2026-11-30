

Automatique



image.png
explique le X,Y suit P
Dans cette formule :

R(f)=E 
(X,Y)∼P
​
 [ℓ(Y,f(X))]
le symbole

(X,Y)∼P
veut dire :

Le couple aléatoire 
(X,Y) est distribué selon la loi de probabilité 
P.

Autrement dit, 
P décrit comment sont générées les données dans le monde réel.

Intuition
Imagine un problème de classification de mails :

X = contenu du mail
Y = label réel (spam ou non spam)
La distribution 
P est la façon dont les mails apparaissent naturellement :

80 % de mails normaux
20 % de spams
certains mots sont fréquents dans les spams, etc.
Quand on écrit

E 
(X,Y)∼P
​
 [ℓ(Y,f(X))]
on dit :

« Je prends un nouveau couple 
(X,Y) tiré selon la vraie distribution 
P, je regarde l'erreur de mon modèle 
f, puis je fais la moyenne sur tous les couples possibles. »

Pourquoi un couple 
(X,Y) ?
Parce que la perte dépend :

de la véritable réponse 
Y,
de la prédiction 
f(X).
On a donc besoin de tirer les deux ensemble.

Exemple 0/1 loss
ℓ(Y,f(X))={ 
1
0
​
  
si Y

=f(X)
sinon
​
 
Alors

R(f)=E 
(X,Y)∼P
​
 [ℓ(Y,f(X))]=P(Y

=f(X)).
Ici le risque est simplement la probabilité de se tromper sur une nouvelle observation tirée selon 
P.

Donc :

(X,Y)∼P
signifie simplement :

« On suppose qu'il existe une distribution de probabilité 
P sur les données, et le couple entrée-sortie 
(X,Y) est tiré selon cette distribution. »






mais du coup P c la distribution qu'on chervhe à trouver ? je croyais que c'était f tel que Y=f(X) + epsilon qu'on cherchait
En fait, tu mélanges deux niveaux différents.

Niveau 1 : le vrai monde
On suppose qu'il existe une distribution inconnue 
P sur les couples 
(X,Y).

(X,Y)∼P
Ça veut juste dire :

les données sont générées selon une loi de probabilité inconnue.

Par exemple :

X	Y
âge, salaire	achète ou non
image	chat ou chien
caractéristiques d'une maison	prix
La distribution 
P décrit à la fois :

quelles valeurs de 
X apparaissent souvent ;
comment 
Y dépend de 
X.
Niveau 2 : ce qu'on cherche
On cherche une fonction

f:X↦Y
qui minimise le risque

R(f)=E 
(X,Y)∼P
​
 [ℓ(Y,f(X))].
Donc oui, c'est bien 
f qu'on cherche, pas 
P.

Le problème est que le risque dépend de 
P, mais 
P est inconnue.

Et le modèle 
Y=f(X)+ε ?
Ça, c'est le cadre de la régression.

On suppose alors qu'il existe une vraie fonction 
f 
∗
  telle que

Y=f 
∗
 (X)+ε
où 
ε est un bruit aléatoire.

Dans ce cas :

P est toujours la distribution des couples 
(X,Y) ;
l'équation 
Y=f 
∗
 (X)+ε est simplement une façon particulière de décrire cette distribution.
Autrement dit :

Y=f 
∗
 (X)+ε
implique une certaine distribution 
P.

Mais l'inverse n'est pas forcément vrai : on peut définir 
P sans jamais écrire 
Y=f(X)+ε.

Vision machine learning moderne
On part simplement de :

(X,Y)∼P
sans supposer forcément un modèle particulier.

Puis on cherche

f 
∗
 =arg 
f
min
​
 R(f).
La fameuse relation

Y=f(X)+ε
est surtout une hypothèse de modélisation utilisée en statistique classique et en régression.

Donc :

P = la vraie distribution des données (inconnue).
f = le prédicteur que l'on cherche.
Y=f 
∗
 (X)+ε = une hypothèse possible sur la façon dont 
P génère les données.





L'unité statistique est initialement les logs, on la fait devenir le couple (i,t) = (utilisateur, date de coupure)

On crée artificiellement une situation de prédiction à partir des données historiques du train, car on nous demande de prédire dans le test si l'user va churn entre le 20 et 30 novembre, mais dans le train on a des données que jusqu'au 20.

Dates de coupure admissibles ? -t < date de churn de i -borne inf : 8 octobre si on veut 7 jours d'historique -borne sup : 10 novembre, on a besoin de 10 jours d'observations pour déterminer la target -pour une date de coupure le 15 novembre, on saura pas si l'user churn entre le 20 et 25 novembre : problème de censure à droite. Pour une date de coupure entre le 10 et le 20, conserver uniquement les utilisateurs qui churnent effectivement avant le 20 introduirait un biais de selection: le choix de nos observations dépendant de la variable target, c'est un crime statistique. Pour un premier modèle de classification classique, nous nous limiterons donc aux dates de coupure pour lesquelles la totalité de la fenêtre de prédiction est observable. On doit donc se limiter aux (i,t) avec t < 10 novembre.

Construire la target: Pour chaque observation (couple admissible (i,t)), on définit la target [ Y_{i,t}= \mathbb{1}_{{t

Construction du jeu d'entraînement
L'unité statistique initiale est le log d'événement. Pour transformer le problème en tâche de prédiction supervisée, on redéfinit l'unité statistique comme un couple (utilisateur, date de coupure).

L'idée est de recréer artificiellement, à partir des données historiques du train, la situation rencontrée sur le jeu de test. Dans le test, il faut prédire si un utilisateur va churner entre le 20 et le 30 novembre alors que les données observées s'arrêtent au 20 novembre. Il faut donc construire des exemples analogues dans le train.

Choix des dates de coupure
Une date de coupure n'est admissible que si l'ensemble de la fenêtre de prédiction est observable.

Plusieurs contraintes s'appliquent :

La date de coupure doit être antérieure à la date éventuelle de churn de l'utilisateur.
On fixe une borne inférieure au 8 octobre afin de disposer d'au moins 7 jours d'historique pour construire certaines variables explicatives.
La borne supérieure est le 10 novembre, car la target est définie sur les 10 jours suivant la date de coupure.
Au-delà du 10 novembre apparaît un problème de censure à droite. Par exemple, pour une date de coupure au 15 novembre, il est impossible de savoir si l'utilisateur churnera entre le 20 et le 25 novembre puisque cette période n'est pas observée dans les données d'entraînement.

Il serait également incorrect de conserver, pour les dates de coupure comprises entre le 10 et le 20 novembre, uniquement les utilisateurs dont on observe effectivement le churn avant le 20 novembre. Cela introduirait un biais de sélection puisque le choix des observations dépendrait directement de la variable cible.

Pour un premier modèle de classification classique, on se limite donc aux couples (utilisateur, date de coupure) dont la date de coupure est strictement antérieure au 10 novembre.

Construction de la cible
Pour chaque couple admissible (utilisateur, date de coupure), la cible vaut :

1 si l'utilisateur churn au cours des 10 jours suivant la date de coupure ;
0 sinon.
Autrement dit, on cherche à prédire si un churn se produira dans l'horizon de prédiction de 10 jours.

Choix de la fréquence des coupures
Les dates de coupure peuvent être générées quotidiennement.

Cette approche présente l'avantage d'augmenter fortement le nombre d'observations disponibles. En contrepartie :

les observations associées à un même utilisateur deviennent fortement corrélées ;
certains utilisateurs contribuent davantage à la fonction de perte car ils apparaissent plus souvent dans le jeu d'entraînement.
Cette pondération implicite n'est pas nécessairement problématique mais doit être gardée à l'esprit lors de l'interprétation des résultats.

Feature Engineering
L'enjeu principal est de condenser plusieurs centaines d'événements par utilisateur en un vecteur de caractéristiques de dimension fixe tout en conservant le maximum d'information pertinente.

Variables de profil
Tenure

Ancienneté de l'utilisateur depuis son inscription.

Un utilisateur récemment inscrit peut avoir un comportement différent d'un utilisateur fidèle depuis plusieurs mois.

Level

Variable binaire indiquant le type d'abonnement :

0 : offre gratuite ;
1 : offre payante.
Les utilisateurs en offre gratuite présentent généralement un risque de churn plus élevé.

Variables d'activité récente
Activity

Temps écoulé depuis la dernière activité observée.

Une augmentation de cette durée peut signaler un désengagement progressif.

Last Page

Encodage de la dernière page visitée avant la date de coupure.

Certaines pages sont particulièrement informatives :

Thumbs Down ;
Cancel ;
Downgrade.
Elles peuvent constituer des signaux précurseurs d'un churn imminent.

Dislike Rate

Rapport entre le nombre d'actions Thumbs Down et le nombre d'écoutes de morceaux (NextSong).

Un taux élevé peut refléter une dégradation de l'expérience utilisateur.

Variables d'intensité d'usage
Items in Last 7 Days

Nombre total d'actions effectuées durant les 7 jours précédant la date de coupure.

Time Spent in Last 7 Days

Temps total passé sur la plateforme durant les 7 derniers jours.

Utiliser uniquement une moyenne ferait perdre une partie importante de l'information sur l'intensité réelle de l'activité.

Variables d'évolution comportementale
Le niveau absolu d'activité est souvent moins informatif que son évolution.

On construit donc des variables de variation mesurant l'écart entre deux fenêtres temporelles successives.

Par exemple :

activité des 7 derniers jours ;
activité observée entre 7 et 14 jours avant la date de coupure.
L'objectif est de détecter les ruptures de comportement :

baisse soudaine de consommation ;
diminution du temps passé ;
chute du nombre de sessions ;
réduction du nombre d'écoutes.
Ces changements sont souvent plus prédictifs du churn que le niveau d'activité lui-même.

Exploiter plusieurs échelles temporelles
Une même caractéristique peut être calculée sur plusieurs horizons temporels :

1 jour ;
7 jours ;
14 jours ;
30 jours.
Cette stratégie permet de capturer simultanément :

les changements très récents ;
les tendances de moyen terme ;
les comportements structurels de long terme.
Le modèle dispose ainsi d'une vision plus complète de la dynamique d'engagement de chaque utilisateur.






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

\mathbb{1}_{\{t

Construction du jeu d'entraînement
L'unité statistique est initialement le log d'événement. Pour transformer le problème en tâche de prédiction supervisée, on redéfinit l'unité statistique comme le couple (i,t) = (utilisateur, date de coupure).

On crée artificiellement une situation de prédiction à partir des données historiques du train. En effet, dans le jeu de test, il faut prédire si un utilisateur va churner entre le 20 et le 30 novembre alors que seules les données antérieures au 20 novembre sont observées. L'objectif est donc de reproduire cette situation dans le train.

Dates de coupure admissibles
Une date de coupure t est admissible si :

t < date de churn de l'utilisateur i ;
t est suffisamment éloignée du début des données pour permettre la construction des variables explicatives ;
l'intégralité de la fenêtre de prédiction est observable.
On fixe ainsi :

une borne inférieure au 8 octobre si l'on souhaite disposer de 7 jours d'historique ;
une borne supérieure au 10 novembre, car la target est définie sur les 10 jours suivant la date de coupure.
Pourquoi ne pas utiliser des dates de coupure après le 10 novembre ?

Considérons une date de coupure au 15 novembre. Pour déterminer la target, il faudrait savoir si l'utilisateur churn entre le 15 et le 25 novembre. Or les données d'entraînement s'arrêtent au 20 novembre. On ne peut donc plus observer toute la fenêtre de prédiction. Il s'agit d'un problème classique de censure à droite.

Une autre possibilité consisterait à conserver uniquement les utilisateurs dont le churn est observé avant le 20 novembre. Cela introduirait toutefois un biais de sélection, puisque le choix des observations dépendrait directement de la variable cible. En pratique, cela reviendrait à sélectionner les exemples en fonction de la réponse que l'on cherche à prédire.

Pour un premier modèle de classification classique, on se limite donc aux couples (i,t) tels que :

t < 10 novembre

afin de garantir que la totalité de la fenêtre de prédiction est observable.

Construction de la cible
Pour chaque observation admissible (i,t), on définit :

Y(i,t) = 1 si l'utilisateur churn strictement après t et au plus tard t + 10 jours,

Y(i,t) = 0 sinon.

Autrement dit, la cible indique si l'utilisateur va churner dans les 10 jours suivant la date de coupure.

Choix de la fréquence des coupures
Une possibilité consiste à générer une date de coupure chaque jour pour chaque utilisateur.

Cette stratégie augmente fortement le nombre d'observations disponibles mais présente deux conséquences :

les observations issues d'un même utilisateur sont fortement corrélées ;
certains utilisateurs apparaissent davantage dans le dataset et contribuent donc plus fortement à la loss.
Ce n'est pas nécessairement un problème, mais il faut garder ce phénomène en tête lors de l'interprétation des performances du modèle.

Feature Engineering
L'enjeu est de condenser plusieurs centaines d'événements par utilisateur en un vecteur de dimension fixe tout en conservant un maximum d'information.

Historique utilisateur
Tenure(i,t)

Ancienneté de l'utilisateur à la date t :

Tenure(i,t) = t − Registration(i)

Les utilisateurs récents n'ont souvent pas le même comportement que les utilisateurs historiques.

Type d'abonnement
Level(i,t)

Variable binaire valant :

0 si l'utilisateur est en offre gratuite ;
1 si l'utilisateur est en offre payante.
Les utilisateurs gratuits présentent généralement un risque de churn plus élevé.

Activité récente
Activity(i,t)

Temps écoulé depuis la dernière activité :

Activity(i,t) = t − LastActivity(i)

Une augmentation de cette variable peut signaler un désengagement progressif.

Dernière page visitée
Page(i,t)

One-Hot Encoding de la dernière page visitée avant la date de coupure.

Certaines pages sont particulièrement informatives :

Thumbs Down ;
Cancel ;
Downgrade.
Ces événements constituent souvent des signaux précurseurs de churn.

Indicateur de satisfaction
Dislike Rate(i,t)

Dislike Rate(i,t) = N_ThumbsDown / N_NextSong

Cette variable mesure la proportion de contenus explicitement rejetés par l'utilisateur.

Intensité d'utilisation
ItemInLastSession(i,t)

Nombre d'actions réalisées par l'utilisateur durant les 7 jours précédant la date de coupure.

Time(i,t)

Temps total passé sur la plateforme durant les 7 derniers jours.

Utiliser uniquement une moyenne risquerait de masquer des changements de comportement significatifs.

Détection des ruptures de comportement
Le niveau absolu d'activité est souvent moins informatif que son évolution.

On peut donc construire des variables de variation :

Variation(i,t) = (A(i,[t−7,t]) / (A(i,[t−14,t−7]) + ε)) − 1

où A représente un indicateur d'activité (nombre d'actions, temps passé, nombre de sessions, nombre d'écoutes, etc.).

L'objectif est de détecter des ruptures comportementales :

chute brutale d'activité ;
diminution du nombre de sessions ;
baisse du temps passé ;
réduction du nombre d'écoutes.
Ces changements sont souvent annonciateurs d'un churn futur.

Exploiter plusieurs échelles temporelles
Une même feature peut être calculée sur plusieurs horizons temporels :

1 jour ;
7 jours ;
14 jours ;
30 jours.
Cette approche permet de capturer simultanément :

les comportements très récents ;
les tendances à moyen terme ;
les habitudes structurelles de long terme.
Le modèle dispose ainsi d'une vision plus complète de la dynamique d'engagement de chaque utilisateur.






Il est possible que le contenu généré par l’IA soit incorrect
