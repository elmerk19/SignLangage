"""Télécharge WLASL (sans FiftyOne) : un sous-ensemble léger ou tout le dataset.

Installation : python -m pip install huggingface_hub
Exemples :
    python telecharger_wlasl.py --compter     # statistiques seulement
    python telecharger_wlasl.py               # prototype : 30 mots, 15 vidéos max par mot
    python telecharger_wlasl.py --tout        # tout le dataset (~5,5 Go, ~11 880 vidéos)

Options : --classes 30 --par-classe 15 --min-videos 8 --sortie WLASL --champ gloss
Résultat : WLASL/data/data_0/xxxxx.mp4 + WLASL/labels.csv (video, mot, tags, chemin)
           + WLASL/manquantes.txt (vidéos listées dans samples.json mais absentes du dépôt)
Le script peut être relancé : les fichiers déjà téléchargés ne sont pas retéléchargés.
"""
import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "Voxel51/WLASL"


def trouver_mot(sample: dict, champ: str | None):
    """Retourne (nom_du_champ, mot) pour un échantillon."""
    if champ:
        v = sample.get(champ)
        return champ, (v.get("label") if isinstance(v, dict) else v)
    for cle, v in sample.items():  # ex. {"_cls": "Classification", "label": "book"}
        if isinstance(v, dict) and isinstance(v.get("label"), str):
            return cle, v["label"]
    for cle in ("gloss", "label", "word", "mot", "text"):
        if isinstance(sample.get(cle), str):
            return cle, sample[cle]
    return None, None


def chemin_video(sample: dict) -> str:
    fp = sample["filepath"].replace("\\", "/")
    return fp[fp.index("data/"):] if "data/" in fp else fp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--classes", type=int, default=30, help="nombre de mots à garder")
    p.add_argument("--par-classe", type=int, default=15, help="vidéos max par mot")
    p.add_argument("--min-videos", type=int, default=8, help="vidéos min pour garder un mot")
    p.add_argument("--tout", action="store_true", help="télécharger tous les mots et toutes les vidéos")
    p.add_argument("--part", type=float, default=1.0,
                   help="fraction des vidéos à garder, tirée au hasard dans chaque mot (0.5 = la moitié)")
    p.add_argument("--sortie", default="WLASL")
    p.add_argument("--champ", default=None)
    p.add_argument("--compter", action="store_true")
    p.add_argument("--samples", default=None, help="chemin local de samples.json (tests)")
    p.add_argument("--simule", action="store_true", help="n'appelle pas Hugging Face (tests)")
    a = p.parse_args()
    if a.tout:
        a.classes, a.par_classe, a.min_videos = 10**6, 10**6, 1

    chemin = a.samples or hf_hub_download(REPO, "samples.json", repo_type="dataset")
    with open(chemin, encoding="utf-8") as f:
        samples = json.load(f)["samples"]
    print(f"{len(samples)} échantillons lus.")

    nom_champ, _ = trouver_mot(samples[0], a.champ)
    if nom_champ is None:
        print("Champ du mot introuvable. Voici le 1er échantillon :")
        print(json.dumps(samples[0], indent=2, ensure_ascii=False)[:1500])
        print("Relance avec --champ NOM_DU_CHAMP")
        return
    print(f"Champ utilisé pour le mot : '{nom_champ}'")

    par_mot = defaultdict(list)
    for s in samples:
        _, mot = trouver_mot(s, nom_champ)
        if mot:
            par_mot[mot].append(s)

    compte = Counter({m: len(v) for m, v in par_mot.items()})
    print(f"{len(compte)} mots différents.")
    print("Les 15 mots les plus fréquents :", compte.most_common(15))
    gardes = [m for m, n in compte.most_common() if n >= a.min_videos][: a.classes]
    print(f"{len(gardes)} mots gardés (>= {a.min_videos} vidéos chacun).")
    if a.compter:
        return
    if not gardes:
        print("Aucun mot ne passe le filtre : baisse --min-videos.")
        return

    choisis = [(m, s) for m in gardes for s in par_mot[m][: a.par_classe]]
    if a.part < 1.0:  # sous-ensemble reproductible : même tirage à chaque lancement
        rng = random.Random(0)
        groupes = defaultdict(list)
        for m, s in choisis:
            groupes[m].append((m, s))
        choisis = []
        for m, items in groupes.items():
            rng.shuffle(items)
            choisis += items[: max(1, math.ceil(a.part * len(items)))]
        print(f"Sous-ensemble : {a.part:.0%} des vidéos de chaque mot.")
    sortie = Path(a.sortie)
    sortie.mkdir(exist_ok=True)
    print(f"Téléchargement de {len(choisis)} vidéos dans '{a.sortie}' ...")

    def telecharger(item):
        """Retourne (item, erreur ou None)."""
        _, s = item
        cp = chemin_video(s)
        if (sortie / cp).exists():
            return item, None
        if a.simule:
            return item, "simulation : pas de téléchargement"
        try:
            hf_hub_download(REPO, cp, repo_type="dataset", local_dir=a.sortie)
            return item, None
        except Exception as e:  # fichier absent du dépôt, réseau, etc.
            return item, f"{type(e).__name__}: {str(e)[:120]}"

    with ThreadPoolExecutor(8) as ex:
        resultats = list(ex.map(telecharger, choisis))

    ok = [(m, s) for (m, s), err in resultats if err is None]
    manquantes = [(chemin_video(s), err) for (m, s), err in resultats if err is not None]

    with open(sortie / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "mot", "tags", "chemin"])
        for m, s in ok:
            cp = chemin_video(s)
            w.writerow([Path(cp).stem, m, "|".join(s.get("tags") or []), cp])
    if manquantes:
        with open(sortie / "manquantes.txt", "w", encoding="utf-8") as f:
            for cp, err in manquantes:
                f.write(f"{cp}\t{err}\n")
    print(f"Terminé : {len(ok)} vidéos disponibles, {len(manquantes)} manquantes.")
    print(f"Fichiers : {sortie / 'labels.csv'}" + (f" et {sortie / 'manquantes.txt'}" if manquantes else ""))


if __name__ == "__main__":
    main()