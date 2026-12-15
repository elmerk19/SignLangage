# SIGNLangage

Application de reconnaissance et d'apprentissage de signes isolés (langue des signes américaine, jeu de données WLASL).
Résultats **indicatifs** : le modèle ne connaît qu'un petit vocabulaire. Ce n'est pas un traducteur de conversations
et il ne reconnaît pas la langue des signes marocaine.

## Installation (Windows, Python 3.13, environnement `.venv`)
```
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## 1. Préparer les données et le modèle (une seule fois)
```
python telecharger_wlasl.py --tout                           # vidéos + WLASL/labels.csv
python extraire_keypoints.py                                  # points clés MediaPipe -> WLASL/keypoints
python entrainer_svm.py --mots 30 --min-videos 8 --remplir    # référence (SVM)
python entrainer_gru.py --mots 30 --min-videos 8 --remplir --architecture cnn1d    # modèle final -> modele_gru.pt
python comparer_modeles.py --mots 30 --min-videos 8 --remplir --repetitions 3   # tableau comparatif
python calibrer_rejet.py --modele WLASL\resultats_gru_30mots_remplir_cnn1d\modele_gru.pt --mots 30 --min-videos 8
```
Courbe selon la taille du vocabulaire : `python comparer_modeles.py --remplir --courbe 30:8,100:6,300:4 --modeles svm,gru`

## 2. Dictionnaire, fiches et assistant
```
python creer_dictionnaire.py --modele WLASL\resultats_gru_30mots_remplir_cnn1d\modele_gru.pt   # traductions à relire
python creer_fiches.py --modele WLASL\resultats_gru_30mots_remplir_cnn1d\modele_gru.pt         # fiches.csv
python evaluer_rag.py                                                                    # fixe le seuil d'abstention
```
Ajoute tes propres documents (`.md`, `.txt`, `.pdf`) dans `docs/` : l'assistant les utilise et cite ses sources.
Toutes les fiches sont « a_valider » tant qu'un enseignant ou un admin ne les a pas validées dans l'application.

## 3. Lancer l'API
```
python creer_admin.py                                  # une seule fois : premier administrateur
python -m uvicorn api:app --reload --port 8000
```
Puis ouvrir http://localhost:8000/docs (bouton **Authorize** pour se connecter).

Réglages facultatifs (PowerShell) : `$env:SIGNLANGAGE_MODELE = "..."`, `SIGNLANGAGE_LLM = "ollama"` ou `"groq"`
(avec `SIGNLANGAGE_GROQ_CLE`), `SIGNLANGAGE_EMBED = "multilingue"`. Liste complète en tête de `api.py` et `rag.py`.

## 4. Tests automatiques
```
python -m pytest tests -q
```
Les tests utilisent un petit environnement fabriqué (modèle aléatoire, fausses vidéos, détecteur simulé) : ils vérifient le
fonctionnement de l'API et les droits d'accès, pas la précision du modèle.

## Organisation des fichiers
| Fichier | Rôle |
|---|---|
| `telecharger_wlasl.py`, `extraire_keypoints.py` | données et points clés |
| `entrainer_svm.py`, `entrainer_gru.py`, `comparer_modeles.py`, `calibrer_rejet.py` | modèles, comparaison, calibration et rejet |
| `reconnaissance.py`, `coach.py`, `analyse.py` | reconnaissance d'une vidéo, comparaison DTW, statut lisible |
| `api.py`, `routes_*.py`, `securite.py`, `bd.py`, `fichiers.py`, `etat.py` | API, comptes et rôles, base SQLite |
| `rag.py`, `evaluer_rag.py`, `docs/` | assistant avec citations et abstention |
| `creer_dictionnaire.py`, `creer_fiches.py`, `creer_admin.py` | contenus et premier compte admin |
| `tests/` | tests automatiques |

## Vie privée
Les vidéos envoyées sont supprimées juste après l'analyse. L'historique ne garde que le mot proposé, la confiance et la date
(le nom du fichier seulement pour un utilisateur connecté ; rien d'identifiable pour un visiteur). Un utilisateur peut effacer
son historique ou supprimer son compte. Les mots de passe sont hachés (scrypt).
