@echo off
REM Lance toutes les expériences du projet, les unes après les autres, et garde un journal dans le dossier logs.
REM À lancer depuis le dossier du backend, avec le .venv activé :   lancer_resultats.bat
REM Tu peux arrêter avec Ctrl+C. Le script ne s'arrête pas si une étape échoue : regarde les fichiers de logs.
cd /d "%~dp0"
if not exist logs mkdir logs

echo [1/6] Entrainement du CNN 1D (modele final) sur 30 mots...
python entrainer_gru.py --mots 30 --min-videos 8 --remplir --architecture cnn1d > logs\1_cnn1d_30mots.txt 2>&1

echo [2/6] Calibration et rejet des signes inconnus...
python calibrer_rejet.py --modele WLASL\resultats_gru_30mots_remplir_cnn1d\modele_gru.pt --mots 30 --min-videos 8 > logs\2_calibration.txt 2>&1

echo [3/6] Comparaison des modeles sur 30 mots (3 repetitions)...
python comparer_modeles.py --mots 30 --min-videos 8 --remplir --repetitions 3 > logs\3_comparaison_30mots.txt 2>&1

echo [4/6] Comparaison des modeles sur 100 mots (2 repetitions)...
python comparer_modeles.py --mots 100 --min-videos 6 --remplir --repetitions 2 > logs\4_comparaison_100mots.txt 2>&1

echo [5/6] Courbe selon la taille du vocabulaire (30, 100, 300 mots)...
python comparer_modeles.py --remplir --courbe 30:8,100:6,300:4 --modeles svm,gru > logs\5_courbe_vocabulaire.txt 2>&1

echo [6/6] Evaluation de l'assistant RAG...
if exist questions_rag.csv del questions_rag.csv
python evaluer_rag.py > logs\6_rag.txt 2>&1

echo.
echo Termine. Regarde le dossier logs\ puis envoie-moi les fichiers listes dans mon message.
pause
