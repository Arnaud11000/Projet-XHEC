# Suivi des expériences churn

## 1. Validation adversariale (train au 2018-11-10 vs test au 2018-11-20)

- lignes : train=15500, test=2904
- AUC adversariale, toutes features : **0.734** (0.5 = indiscernables)
- features qui distinguent le plus test et train (part du gain) :

| feature | gain | médiane train 10/11 | médiane test 20/11 |
|---|---|---|---|
| tenure_days | 0.161 | 64.8 | 74 |
| thumbs_up_per_song_30d | 0.029 | 0.0503 | 0.0508 |
| hours_since_last_roll_advert | 0.028 | 293 | 265 |
| hours_since_last_session_start | 0.024 | 78.5 | 78.1 |
| hours_since_last_thumbs_down | 0.024 | 224 | 157 |
| hours_since_last_help | 0.023 | 361 | 238 |
| logout_per_song_30d | 0.022 | 0.014 | 0.0138 |
| home_per_song_30d | 0.021 | 0.0465 | 0.0453 |
| add_to_playlist_per_song_30d | 0.021 | 0.027 | 0.0277 |
| add_friend_per_song_30d | 0.020 | 0.0162 | 0.0171 |

- AUC adversariale sans les 5 premières (tenure_days, thumbs_up_per_song_30d, hours_since_last_roll_advert, hours_since_last_session_start, hours_since_last_thumbs_down) : 0.648

## 2. Versions (même découpage GroupKFold 5 folds par userId)

| version | changement | n feat. | AUC OOF (± écart-type folds) | log-loss OOF | AUC coupure 10/11 | log-loss 10/11 | gardé | score Kaggle |
|---|---|---|---|---|---|---|---|---|
| v1 | v1 baseline (89 features) | 89 | 0.7567 ± 0.0064 | 0.1715 | 0.7644 | 0.1573 | oui |  |
| v2 | + G1_ratios | 96 | 0.7565 ± 0.0059 | 0.1716 | 0.7605 | 0.1579 | non (retiré) |  |
| v3 | + G2_neg_recency | 91 | 0.7561 ± 0.0063 | 0.1717 | 0.7604 | 0.1579 | non (retiré) |  |
| v4 | + G3_subscription | 94 | 0.7560 ± 0.0059 | 0.1716 | 0.7638 | 0.1574 | non (retiré) |  |
| v5 | + G4_last_session | 95 | 0.7559 ± 0.0060 | 0.1717 | 0.7594 | 0.1579 | non (retiré) |  |
| v6 | meilleur jeu + poids linéaire 0.25→1 | 89 | 0.7547 ± 0.0061 | 0.1719 | 0.7610 | 0.1580 |  |  |
| v7 | meilleur jeu + poids exp(-(10/11 - t)/7j) | 89 | 0.7500 ± 0.0069 | 0.1731 | 0.7568 | 0.1587 |  |  |

Groupes gardés : aucun. Règle : un groupe est gardé si l'AUC OOF (toutes coupures) augmente.
