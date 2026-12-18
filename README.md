# SIGNLangage

Application web pour **reconnaître et apprendre des signes isolés** de la langue des signes américaine (ASL, jeu de données WLASL).
Projet de fin d'année (PFA) — EMSI Casablanca.

> **Limites à connaître.** Le modèle reconnaît des **signes isolés** d'un vocabulaire limité (100 mots dans la version de démonstration).
> Ce n'est pas un traducteur de phrases, et il ne reconnaît pas la langue des signes marocaine.
> Les résultats sont indicatifs : le test est petit et les mots sont choisis parmi les plus reconnaissables.

## Ce que fait l'application

| Page | À quoi elle sert |
|---|---|
| **Reconnaître** | Envoyer une courte vidéo, ou utiliser l'onglet **En direct** (la webcam envoie les images en continu par WebSocket `/reconnaitre/direct`, sans relancer un clip à chaque signe). Le site propose les 3 mots les plus probables avec leur confiance, ou dit qu'il n'est pas sûr. |
| **Dictionnaire** | Chercher un mot (anglais, français, arabe), lire sa définition et voir les vidéos de référence et le geste animé. |
| **Apprendre** | Leçons, quiz, révisions, exercices de pratique devant la caméra et progression. |
| **Assistant** | Poser une question. Réponse construite à partir des fiches et des documents du projet (RAG), avec les sources citées, les vidéos de référence du signe, et un refus de répondre quand l'information n'existe pas. |
| **Contributions** | Proposer une traduction ou une vidéo. Un enseignant ou un administrateur valide. |
| **Admin** | Gérer les comptes, les rôles et les fiches à valider. |

Rôles : apprenant, enseignant, administrateur, visiteur.

## Captures d'écran

![Connexion](docs/images/connexion.png)
![Reconnaître](docs/images/reconnaitre.png)
![Dictionnaire](docs/images/dictionnaire.png)
![Apprendre](docs/images/apprendre.png)
![Assistant](docs/images/assistant.png)

## Comment ça marche

```mermaid
flowchart LR
    V[Vidéo ou caméra] --> M[MediaPipe : points clés des mains et du corps]
    M --> S[Séquence de 32 images × 149 valeurs]
    S --> R[Réseau CNN 1D, ensemble de 5]
    R --> T[Top-3 + confiance]
    T --> UI[Interface React]
    Q[Question] --> E[Embeddings + FAISS]
    E --> P[3 passages : fiches et documents]
    P --> L[LLM local Ollama]
    L --> UI
```

- **Reconnaissance** : MediaPipe extrait la position des mains et du haut du corps. Un réseau de neurones (CNN 1D, ensemble de 5 réseaux, pré-entraîné sur tous les mots) prédit le signe.
- **Assistant (RAG)** : les fiches du dictionnaire et les documents de `docs/` sont découpés et transformés en vecteurs (modèle multilingue `paraphrase-multilingual-MiniLM-L12-v2`, index FAISS, sélection MMR). Un LLM local (Ollama, `llama3.2:3b`) reformule uniquement les passages trouvés et cite ses sources. Si aucun passage n'est assez proche, l'assistant répond qu'il ne sait pas.
- **Technologies** : Python, PyTorch, scikit-learn, MediaPipe, FastAPI, SQLite, JWT, React 18, Vite.

## Résultats (test séparé, ensemble de 5 réseaux avec pré-entraînement)

| Mots | Premier choix | Top-3 | Hasard |
|---|---|---|---|
| 20 | 82,5 % | 95 % | 5 % |
| 30 | 75,0 % | 93 % | 3,3 % |
| 50 | 66,0 % | 82 % | 2 % |
| **100** | **65,8 %** | **84,6 %** | 1 % |
| 200 | 57,7 % | 76,8 % | 0,5 % |

La précision baisse quand le vocabulaire grandit : peu de vidéos par mot (2 à 5 pour la plupart).
Les lots de départ ne sont pas identiques d'une ligne à l'autre (100 à 300 mots), la comparaison est donc approximative.
Le test contient peu de vidéos : l'incertitude est de plusieurs points. Les mots sont choisis sur train + validation, jamais sur le test.
Un entraînement sur les 1 985 mots n'a pas abouti pour l'instant (précision au niveau du hasard) : c'est une limite connue.

## Installation (Windows, Python 3.13, environnement `.venv`)
```
.venv\Scripts\activate
python -m pip install -r requirements.txt
cd frontend
npm install
```

## 1. Préparer les données et le modèle (une seule fois)
```
python telecharger_wlasl.py --tout                           # vidéos + WLASL/labels.csv
python extraire_keypoints.py --workers 4                      # points clés MediaPipe -> WLASL/keypoints
python entrainer_svm.py --mots 30 --min-videos 8 --remplir    # référence (SVM)
python comparer_modeles.py --mots 30 --min-videos 8 --remplir --repetitions 3   # tableau comparatif
```
Modèle final (pré-entraînement sur toutes les vidéos, ensemble de réseaux, 100 mots) :
```
python ameliorer_precision.py --pretrain --comparer-sans-pretrain --remplir --architecture cnn1d --mots 200 --min-videos 5 --tailles 100 --n-final 100
python calibrer_rejet.py --modele WLASL/resultats_precision/modele_gru.pt --temperature 1.0 --rejet-cible 0.30
```
Les résultats sont dans `WLASL/resultats_precision/` (`precision_vs_mots.csv`, `mots_classes.csv`, `modele_gru.pt`).
Autres commandes utiles : `python entrainer_gru.py --help` (dont `--tout` pour un modèle final sur toutes les vidéos et `--arret-sur acc`).

> **Attention :** si un fichier `WLASL/modele_complet.pt` existe (créé par `entrainer_gru.py --mots 0`), l'API le charge toute seule quand
> `SIGNLANGAGE_MODELE` n'est pas défini. Définis toujours `SIGNLANGAGE_MODELE` pour choisir le modèle de démonstration.

## 2. Dictionnaire, fiches et assistant
```
python creer_dictionnaire.py --modele WLASL\resultats_precision\modele_gru.pt
python creer_fiches.py --modele WLASL\resultats_precision\modele_gru.pt
python evaluer_rag.py --embed embeddings
```
Ajoute tes propres documents (`.md`, `.txt`, `.pdf`) dans `docs/` : l'assistant les utilise et cite ses sources.
Les fiches restent « non validées » tant qu'un enseignant ou un administrateur ne les a pas validées dans l'application.

### RAG local (sans Internet pour répondre)
```
python -m pip install sentence-transformers faiss-cpu
ollama pull llama3.2:3b
```
Réglages (PowerShell) :
```
$env:SIGNLANGAGE_LLM="ollama"
$env:SIGNLANGAGE_OLLAMA_MODELE="llama3.2:3b"
$env:SIGNLANGAGE_EMBED="embeddings"
```
Plan B : `$env:SIGNLANGAGE_LLM="groq"` avec `$env:GROQ_API_KEY` (service en ligne, **ne jamais mettre la clé dans le code ni dans Git**).
Vérifier : `http://localhost:8000/sante` doit montrer la recherche par embeddings et le LLM choisi.

## 3. Lancer l'application
Premier lancement, un administrateur :
```
python creer_admin.py
```
Terminal 1 — API :
```
$env:SIGNLANGAGE_MODELE="WLASL/resultats_precision/modele_gru.pt"
python -m uvicorn api:app --reload --port 8000
```
Terminal 2 — site :
```
cd frontend
npm run dev
```
Ouvrir l'adresse affichée (souvent http://localhost:5173). La documentation de l'API est sur http://localhost:8000/docs.

## 4. Tests automatiques
```
python -m pytest tests -q
```
Les tests utilisent un petit environnement fabriqué (modèle aléatoire, fausses vidéos, détecteur simulé) : ils vérifient le
fonctionnement de l'API et les droits d'accès, pas la précision du modèle.

## Organisation des fichiers
| Fichier ou dossier | Rôle |
|---|---|
| `telecharger_wlasl.py`, `extraire_keypoints.py` | données et points clés |
| `entrainer_svm.py`, `entrainer_gru.py`, `comparer_modeles.py`, `ameliorer_precision.py`, `calibrer_rejet.py` | modèles, comparaison, précision, calibration et rejet |
| `reconnaissance.py`, `coach.py`, `analyse.py` | reconnaissance d'une vidéo ou de la caméra, comparaison DTW, statut lisible |
| `api.py`, `routes_*.py`, `securite.py`, `bd.py`, `fichiers.py`, `etat.py` | API, comptes et rôles, base SQLite |
| `rag.py`, `evaluer_rag.py`, `docs/` | assistant avec citations et abstention |
| `creer_dictionnaire.py`, `creer_fiches.py`, `creer_admin.py` | contenus et premier compte admin |
| `frontend/` | site React (Vite) |
| `tests/` | tests automatiques |

## Vie privée
Les vidéos envoyées sont supprimées juste après l'analyse. L'historique ne garde que le mot proposé, la confiance et la date
(le nom du fichier seulement pour un utilisateur connecté ; rien d'identifiable pour un visiteur). Un utilisateur peut effacer
son historique ou supprimer son compte. Les mots de passe sont hachés (scrypt). Le flux en direct n'enregistre ni images ni historique.

## Limites et perspectives
- Signes isolés seulement, ASL seulement, vocabulaire limité.
- Le rejet des signes inconnus est faible (AUROC ≈ 0,69) : l'application montre donc le top-3 plutôt que de refuser.
- Fiches non validées par un expert ; la validation reste à faire.
- Test petit : les pourcentages sont indicatifs.
- Perspectives : plus de vidéos par mot, vidéos de la langue des signes marocaine, validation par des experts, reconnaissance de phrases.

## Auteur
KIMATH Elmer, Khalid Sammar — EMSI Casablanca. 
