# SIGNLangage

Application de reconnaissance et d'apprentissage de signes isolés (langue des signes américaine, jeu de données WLASL).
Ce n'est pas un traducteur de conversations et il ne reconnaît pas la langue des signes marocaine.
Les résultats restent **indicatifs**.

## Installation (Windows, Python 3.13, environnement `.venv`)
```
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## 1. Préparer les données et le modèle (une seule fois)

Vocabulaire **complet** WLASL (environ 2000 signes ; `--mots 0` = tous les mots qui ont assez de vidéos) :

```
python telecharger_wlasl.py --tout
python extraire_keypoints.py
python entrainer_gru.py --mots 0 --min-videos 2 --remplir --architecture cnn_gru --cachee 128 --batch 16 --lr 1e-3 --equilibre
python calibrer_rejet.py --modele WLASL\resultats_gru_*mots_remplir_cnn_gru\modele_gru.pt --mots 0 --min-videos 2
```

Le réseau `cnn_gru` ajoute les vitesses du geste, un CNN temporel, un GRU, mixup, pondération des classes et un learning rate cosine. Avec ~2000 classes, l'accuracy top-1 baisse forcément (beaucoup de signes n'ont que 2–5 vidéos) : regarde surtout le **top-3** et le rejet calibré.

Référence plus petite (plus d'exemples par mot, précision plus haute) :

```
python entrainer_gru.py --mots 30 --min-videos 8 --remplir --architecture cnn_gru
python comparer_modeles.py --mots 30 --min-videos 8 --remplir --repetitions 3
```

Courbe selon la taille du vocabulaire : `python comparer_modeles.py --remplir --courbe 30:8,100:6,300:4 --modeles svm,gru,cnn_gru`

Avec `--mots 0`, une copie est aussi écrite dans `WLASL/modele_complet.pt`. L'API la charge toute seule s'il n'y a pas de variable `SIGNLANGAGE_MODELE`.

Pour forcer un autre fichier :

```
$env:SIGNLANGAGE_MODELE = "WLASL\resultats_gru_XXXX_remplir_cnn_gru\modele_gru.pt"
```

(remplace le dossier par celui affiché à la fin de l'entraînement)

## 2. Dictionnaire, fiches et assistant RAG
```
python creer_dictionnaire.py --modele WLASL\resultats_gru_XXXX_remplir_cnn_gru\modele_gru.pt
python creer_fiches.py --modele WLASL\resultats_gru_XXXX_remplir_cnn_gru\modele_gru.pt
python evaluer_rag.py --embed embeddings
```

L'assistant est un **RAG vectoriel** : embeddings `sentence-transformers` (multilingue), index FAISS, recouvrement des passages, MMR. Le score est la similarité cosinus, sans TF-IDF. TF-IDF ne sert que si `SIGNLANGAGE_EMBED=tfidf` (tests) ou si le modèle d'embeddings n'est pas installé.

Ajoute tes propres documents (`.md`, `.txt`, `.pdf`) dans `docs/`. Toutes les fiches sont « a_valider » tant qu'un enseignant ou un admin ne les a pas validées.

## 3. Lancer l'API
```
python creer_admin.py
python -m uvicorn api:app --reload --port 8000
```

Frontend : `cd frontend && npm install && npm run dev` (http://localhost:5173).

Dans **Reconnaître**, l'onglet **En direct** envoie les images de la webcam en continu (WebSocket `/reconnaitre/direct`) : plus besoin de relancer un clip à chaque signe. Les trames ne sont pas enregistrées.

Réglages (PowerShell) : `$env:SIGNLANGAGE_MODELE = "..."`, `SIGNLANGAGE_LLM = "ollama"` ou `"groq"`
(avec `SIGNLANGAGE_GROQ_CLE`), `SIGNLANGAGE_EMBED = "embeddings"` (défaut) ou `"tfidf"`.

## 4. Tests automatiques
```
python -m pytest tests -q
```
Les tests utilisent un petit environnement fabriqué (modèle aléatoire, fausses vidéos, détecteur simulé).

## Organisation des fichiers
| Fichier | Rôle |
|---|---|
| `telecharger_wlasl.py`, `extraire_keypoints.py` | données et points clés |
| `entrainer_svm.py`, `entrainer_gru.py`, `comparer_modeles.py`, `calibrer_rejet.py` | modèles, comparaison, calibration et rejet |
| `reconnaissance.py`, `coach.py`, `analyse.py` | reconnaissance d'une vidéo ou d'un flux, DTW, statut lisible |
| `api.py`, `routes_*.py`, `securite.py`, `bd.py`, `fichiers.py`, `etat.py` | API, comptes et rôles, base SQLite, WebSocket temps réel |
| `rag.py`, `evaluer_rag.py`, `docs/` | assistant RAG (embeddings + citations + abstention) |
| `creer_dictionnaire.py`, `creer_fiches.py`, `creer_admin.py` | contenus et premier compte admin |
| `tests/` | tests automatiques |

## Vie privée
Les vidéos envoyées (fichier ou clip) sont supprimées juste après l'analyse. Le flux **en direct** n'écrit pas l'historique. L'historique ne garde que le mot proposé, la confiance et la date
(le nom du fichier seulement pour un utilisateur connecté). Un utilisateur peut effacer
son historique ou supprimer son compte. Les mots de passe sont hachés (scrypt).
