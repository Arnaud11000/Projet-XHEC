# Kivora — AI Customer Support

## 1. Présentation du projet

Cette solution automatise le traitement des demandes de support client de Kivora à l'aide de n8n et de modèles d'intelligence artificielle.

Elle permet de :
- Identifier le client et son abonnement.
- Classifier et prioriser les demandes entrantes.
- Détecter les demandes sensibles et les tentatives de manipulation de l'IA.
- Générer des réponses à partir de la documentation métier validée.
- Transférer les demandes non automatisables vers une interface de traitement humain.

## 2. Architecture et structure du repository

| Dossier | Contenu |
|---|---|
| `workflows/` | Les trois workflows n8n au format JSON |
| `database/` | Les Data Tables au format CSV |
| `docs/` | Documentation métier et schéma d'architecture |

### Workflows

- **AI Customer Support** : traitement des demandes entrantes et génération des réponses.
- **Human Review Dashboard** : interface de traitement des demandes escaladées.
- **Evaluation** : exécution automatisée des tickets de test, sans envoi réel d'emails.

## 3. Installation

### 3.1. Prérequis

- Une instance n8n.
- Une boîte email dédiée au support client.
- Un modèle de langage accessible depuis n8n.

Le prototype a été développé sur une instance n8n locale avec Ollama, sans recours à une API IA payante.

### 3.2. Importation des bases de données

Depuis l'interface Data Tables de n8n, importer les fichiers CSV disponibles dans le dossier `database/`.

| Table | Fonction |
|---|---|
| Accounts | Référentiel des comptes clients |
| Knowledge Base | Documentation métier |
| Tickets | Tickets de test initiaux |
| Tickets - TEST | Tickets de test complémentaires |
| Human Review Queue | File d'attente des demandes escaladées |

La Human Review Queue doit être initialement vide. Si l'importation du CSV vide échoue, créer manuellement la table à partir des colonnes fournies.

Vérifier les types des colonnes, notamment les booléens et les dates.

### 3.3. Importation des workflows

1. Importer les trois fichiers JSON depuis l'interface n8n.
2. Associer chaque node Data Table à la table correspondante.
3. Dans le workflow Evaluation, sélectionner le workflow AI Customer Support dans le node d'appel du sous-workflow.
4. Configurer les credentials email et IA.

## 4. Configuration

### 4.1. Réception des emails — IMAP

Dans le workflow AI Customer Support, configurer le node `Email Trigger (IMAP)` avec les identifiants de la boîte mail du support.

Exemple pour Gmail :

| Paramètre | Valeur |
|---|---|
| Host | imap.gmail.com |
| Port | 993 |
| SSL/TLS | Activé |
| User | Adresse email du support |
| Password | Mot de passe d'application |

Le filtre `[KIVORA TEST]`, utilisé pendant le développement, doit être retiré lors de la mise en service.

### 4.2. Envoi des emails — SMTP

Configurer les nodes `Send Email` des workflows AI Customer Support et Human Review Dashboard.

Exemple pour Gmail :

| Paramètre | Valeur |
|---|---|
| Host | smtp.gmail.com |
| Port | 465 |
| SSL/TLS | Activé |
| User | Adresse email du support |
| Password | Mot de passe d'application |

Pour Gmail, activer la double authentification et générer un mot de passe d'application si cette option est autorisée.

Vérifier que l'adresse du destinataire est dynamiquement récupérée depuis le ticket et qu'aucune adresse de test ne subsiste.

Les credentials ne sont pas inclus dans le repository et doivent être configurés lors de l'installation.

### 4.3. Configuration des modèles IA

Le prototype utilise les modèles suivants :

- `qwen3:4b`
- `qwen3:4b-instruct`

Pour une installation locale, installer Ollama et télécharger les modèles :

```bash
ollama pull qwen3:4b
ollama pull qwen3:4b-instruct
```

Configurer les credentials Ollama dans n8n avec l'adresse du serveur local :

```
http://localhost:11434
```

Dans le cadre d'un déploiement sur n8n Cloud, utiliser un serveur Ollama distant sécurisé ou un fournisseur de modèles IA accessible en ligne.

En cas de changement de modèle, relancer les tests afin de vérifier la qualité des réponses et le respect des règles métier.

## 5. Utilisation quotidienne

### Traitement automatique

Une fois le workflow activé, chaque email entrant est analysé. Les demandes éligibles à l'automatisation reçoivent une réponse fondée sur la documentation métier.

Les autres demandes sont transférées dans la Human Review Queue.

### Traitement humain

Les agents support accèdent au formulaire du workflow Human Review Dashboard.

Ils peuvent :
1. Consulter les tickets en attente, classés par priorité.
2. Sélectionner une demande.
3. Consulter le message client et le motif d'escalade.
4. Rédiger et envoyer une réponse.
5. Mettre automatiquement à jour le statut du ticket.

L'accès à cette interface doit être sécurisé avant toute utilisation en production.

## 6. Maintenance

### 6.1. Ajouter ou modifier un compte client

Depuis la Data Table Accounts, ajouter ou modifier une ligne contenant les informations suivantes :

- `account_id` : identifiant unique du compte.
- `societe` : nom de l'entreprise.
- `offre` : Starter, Pro ou Enterprise.
- `domaine` : domaine de l'entreprise.
- `pays` : pays du client.
- `admin_email` : adresse email utilisée pour identifier le compte.

Les modifications sont automatiquement prises en compte lors du traitement des prochains tickets.

Dans le prototype, l'identification repose sur l'adresse email renseignée dans `admin_email`. Un expéditeur non reconnu est transféré vers le support humain.

### 6.2. Mettre à jour la documentation métier

Depuis la Data Table Knowledge Base, modifier ou ajouter les documents concernés.

Les principaux champs sont :

- `category` : catégorie de la documentation.
- `title` : titre du document.
- `content` : contenu du document.
- `version` : numéro de version.
- `updated_at` : date de mise à jour.
- `owner` : responsable du document.
- `validated` : statut de validation.

Les documents obsolètes doivent être désactivés et les nouvelles versions validées avant utilisation.

La politique générale de support doit être maintenue à jour dans la ligne prévue à cet effet.

Aucun réentraînement du modèle IA n'est nécessaire pour actualiser les informations métier.

### 6.3. Modifier les règles de priorisation

Les règles de priorisation sont centralisées dans le node `Business Rules` du workflow AI Customer Support.

Elles peuvent être adaptées en fonction des engagements contractuels et des besoins opérationnels de Kivora.

## 7. Tests et limites du prototype

Le workflow Evaluation permet de tester le comportement de la solution sur un ensemble de tickets, sans envoyer d'emails ni alimenter la file de traitement humain.

Pour lancer une évaluation, sélectionner la même table de tickets dans les deux workflows concernés et exécuter le workflow Evaluation.

Une évaluation est recommandée après toute modification importante des modèles IA, de la documentation ou des règles métier.

Avant un déploiement en production, une attention particulière devra être portée aux éléments suivants :

- Sécurisation de l'interface de traitement humain.
- Gestion des accès et des données personnelles.
- Supervision des erreurs et des exécutions.
- Prévention des traitements en double.
- Gestion des expéditeurs multiples pour un même compte client.
- Validation des performances du modèle IA retenu.

La solution constitue un prototype fonctionnel destiné à démontrer la faisabilité de l'automatisation du support client de Kivora.