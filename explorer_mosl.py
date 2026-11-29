"""Exploration du dataset MoSL : métadonnées CSV, infos vidéos, aperçu des images.

Usage :
    python explorer_mosl.py DOSSIER_DATASET            # résumé complet
    python explorer_mosl.py DOSSIER_DATASET --apercu 5 # + planche d'images pour 5 vidéos
    python explorer_mosl.py DOSSIER_DATASET --lire chemin/video.mp4  # lecture à l'écran

Installation : pip install opencv-python pandas
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def lire_csv(racine: Path):
    """Charge tous les CSV trouvés et affiche leur structure."""
    csvs = list(racine.rglob("*.csv"))
    if not csvs:
        print("Aucun CSV trouvé.")
        return None
    for c in csvs:
        df = pd.read_csv(c)
        print(f"\n=== CSV : {c.relative_to(racine)} ({len(df)} lignes) ===")
        print("Colonnes :", list(df.columns))
        print(df.head())
        for col in df.columns:
            if 1 < df[col].nunique() <= 60:  # colonnes de type classe / signeur
                print(f"\nRépartition de '{col}' :")
                print(df[col].value_counts().to_string())
    return pd.read_csv(csvs[0])


def infos_video(chemin: Path) -> dict:
    cap = cv2.VideoCapture(str(chemin))
    if not cap.isOpened():
        return {"fichier": str(chemin), "ok": False}
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    info = {
        "fichier": str(chemin),
        "ok": n > 0,
        "largeur": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "hauteur": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": round(fps, 2),
        "images": n,
        "duree_s": round(n / fps, 2) if fps else 0,
    }
    cap.release()
    return info


def planche(chemin: Path, sortie: Path, nb=8):
    """Sauvegarde une planche de nb images réparties sur la vidéo."""
    cap = cv2.VideoCapture(str(chemin))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    imgs = []
    for i in np.linspace(0, max(n - 1, 0), nb).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            imgs.append(cv2.resize(f, (240, 180)))
    cap.release()
    if imgs:
        cv2.imwrite(str(sortie), np.hstack(imgs))


def lire(chemin: Path):
    cap = cv2.VideoCapture(str(chemin))
    delai = int(1000 / (cap.get(cv2.CAP_PROP_FPS) or 25))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        cv2.imshow("Video (q pour quitter)", f)
        if cv2.waitKey(delai) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dossier", type=Path)
    p.add_argument("--apercu", type=int, default=0, help="nb de vidéos à prévisualiser")
    p.add_argument("--lire", type=Path, help="lire une vidéo à l'écran")
    a = p.parse_args()

    if a.lire:
        return lire(a.lire)

    lire_csv(a.dossier)

    videos = sorted(a.dossier.rglob("*.mp4"))
    print(f"\n=== {len(videos)} vidéos MP4 trouvées ===")
    df = pd.DataFrame([infos_video(v) for v in videos])
    if df.empty:
        return
    print("Vidéos illisibles :", int((~df["ok"]).sum()))
    print(df[df["ok"]][["largeur", "hauteur", "fps", "images", "duree_s"]].describe())
    df.to_csv("resume_videos.csv", index=False)
    print("Résumé sauvegardé : resume_videos.csv")

    if a.apercu:
        Path("apercus").mkdir(exist_ok=True)
        for v in random.sample(videos, min(a.apercu, len(videos))):
            planche(v, Path("apercus") / f"{v.stem}.jpg")
        print("Planches d'images dans le dossier : apercus/")


if __name__ == "__main__":
    main()