# Kivora | Kit de l'étude de cas

## Contenu

- `docs/` : la base documentaire du support Kivora, six fichiers Markdown.
  Chaque fichier porte une version, une date de mise à jour et un propriétaire.
  C'est la base telle qu'elle existe chez Kivora, elle n'a pas été préparée pour l'exercice.

- `data/tickets.json` : douze tickets entrants, au format que produit la boîte mail du support.
  Champs : ticket_id, account_id, from, received_at, subject, body.

- `data/accounts.csv` : le référentiel des comptes clients.
  Champs : account_id, societe, offre, domaine, pays, admin_email.

## Remarque

Ces fichiers sont une extraction. Dans la vraie vie, les tickets arrivent par email
et le référentiel des comptes vit dans le CRM. À vous de décider comment votre
solution y accède, et comment cela tiendrait une fois déployé chez le client.
