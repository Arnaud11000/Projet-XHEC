L'unité statistique est initialement les logs, on la fait devenir le couple (i,t) = (utilisateur, date de coupure)

Notre target est : \[
Y_{i,t}=\mathbf 1_{\{t<T_i\leq t+10\}}
\]


Il y a un décalage temporel entre le test et le train : le train présente des données entre le 1er octobre et le 20 novembre, et le test des données après le 20 novembre, avec d'autres utilisateurs.

Il faut donc créer une période de prédiction artificelle dans notre dataset, qui soit de 10 jours, entre le 1er octobre et le 20 novembre.

On crée donc des périodes de 10 jours durant laquelle on teste si l'utilisateur churn ou pas.

Pourquoi ne pas en créer qu'une seule ? Si un user churn le 15 novembre, pourquoi ne pas mettre la date de cutoff au 5, et regarder le comportement de l'user les jours qui ont précédé cette date ? 

Parce qu'ici, on aurait des observations d'entraînement non représentatives du problème qui nous est posé: on nous demande si un nouvel user va churn DANS LES 10 prochains jours, pas DANS 10 jours. On entraînerait donc notre modèle sur un cas particulier des situations qu'il devra reconnaître en production.

######
I.E: notre échantillon d'entraînement ne serait pas représentatif de la population sur laquelle on souhaite prédire: biais de sélection.
######