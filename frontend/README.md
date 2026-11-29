# SIGNLangage : interface web

React + Vite. Elle parle à l'API FastAPI (dossier du backend).

## Lancer (2 terminaux)

Terminal 1, dans le dossier du backend :

    python -m uvicorn api:app --reload --port 8000

Terminal 2, dans ce dossier :

    npm install
    npm run dev

Ouvre http://localhost:5173

Si l'API n'est pas sur le port 8000 : copie `.env.example` en `.env` et change `VITE_API_URL`.

## Pages

| Page | Ce qu'elle fait | Compte requis |
|---|---|---|
| Reconnaître | fichier ou clip webcam, statut, pistes, historique | non |
| Dictionnaire | recherche, filtres, vidéos de référence, correction par un enseignant | non |
| Apprendre | leçons, quiz, révision, exercice avec coach, progression | quiz et leçons : non |
| Assistant | questions avec sources ou « je ne sais pas » | non |
| Contributions | proposer un signe, valider ou rejeter | oui |
| Admin | statistiques, rôles, historique de tous | admin |

## Notes

- Le jeton de connexion est gardé dans le navigateur (localStorage).
- La webcam demande l'autorisation du navigateur. Sur un autre PC que le tien, elle ne marche qu'en `localhost` ou en HTTPS.
- Pour un fichier à héberger : `npm run build` crée le dossier `dist/`.
