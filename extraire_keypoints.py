"""Extrait les points clés (mains + haut du corps) de chaque vidéo avec MediaPipe.

Installation : python -m pip install mediapipe opencv-python numpy
Exemples :
    python extraire_keypoints.py --limite 20            # test rapide sur 20 vidéos
    python extraire_keypoints.py                        # toutes les vidéos de labels.csv
    python extraire_keypoints.py --workers 4            # plus rapide (4 processus)
    python extraire_keypoints.py --suivi --top-mots 30 --min-videos 8 --workers 4
        # expérience : suivi des mains d'une image à l'autre, sur les 30 mots les plus fréquents

Entrée  : WLASL/labels.csv et les vidéos WLASL/data/...
Sortie  : WLASL/keypoints/<video>.npy, de forme (32, 149), un fichier par vidéo
          WLASL/erreurs_extraction.txt, WLASL/resume_extraction.csv
          Avec --suivi : WLASL/keypoints_suivi/, erreurs_extraction_suivi.txt, resume_extraction_suivi.csv
          (les fichiers sans suivi ne sont jamais modifiés)
Reprise : une vidéo qui a déjà son .npy n'est pas retraitée. Tu peux arrêter (Ctrl+C) et relancer.

Contenu d'une image (149 valeurs) :
    main gauche 21 points x (x, y, z) = 63 | main droite = 63
    haut du corps : nez, épaules, coudes, poignets = 7 points x 3 = 21
    2 indicateurs de présence (main gauche détectée, main droite détectée)
Normalisation : origine au milieu des épaules, unité = distance entre les épaules.
"""
import argparse
import csv
import multiprocessing as mp_proc
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HAND_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
# URL du modèle de pose construite par analogie avec celle des mains (non vérifiée).
POSE_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
IDX_POSE = [0, 11, 12, 13, 14, 15, 16]  # nez, épaules, coudes, poignets
NB_VALEURS = 63 + 63 + 3 * len(IDX_POSE) + 2  # 149


# --------------------------------------------------------------------------
# Détecteurs
# --------------------------------------------------------------------------
class DetecteurMediaPipe:
    def __init__(self, dossier_modeles: Path, sans_pose: bool, video: bool = False):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self.video = video
        # IMAGE : chaque image est analysée seule. VIDEO : les mains sont suivies d'une image à l'autre.
        mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
        self.mains = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(dossier_modeles / "hand_landmarker.task")),
                running_mode=mode,
                num_hands=2,
                min_hand_detection_confidence=0.3,
                min_hand_presence_confidence=0.3,
                min_tracking_confidence=0.3,
            )
        )
        self.pose = None
        if not sans_pose:
            self.pose = vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(dossier_modeles / "pose_landmarker_lite.task")),
                    running_mode=mode,
                    num_poses=1,
                )
            )

    def fermer(self):
        self.mains.close()
        if self.pose is not None:
            self.pose.close()

    def points_video(self, frame_bgr, ts_ms: int):
        """Mode suivi : les images doivent arriver dans l'ordre, avec un temps (ms) croissant."""
        return self.points(frame_bgr, ts_ms)

    def points(self, frame_bgr, ts_ms=None):
        """Retourne ({'Left': (21,3)|None, 'Right': ...}, pose (33,3)|None)."""
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        mains = {"Left": None, "Right": None}
        res = self.mains.detect_for_video(image, ts_ms) if self.video else self.mains.detect(image)
        for pts, cat in zip(res.hand_landmarks, res.handedness):
            arr = np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float32)
            cote = cat[0].category_name
            if mains.get(cote) is not None:  # même côté deux fois : on prend l'autre case
                cote = "Right" if cote == "Left" else "Left"
            mains[cote] = arr
        pose = None
        if self.pose is not None:
            rp = self.pose.detect_for_video(image, ts_ms) if self.video else self.pose.detect(image)
            if rp.pose_landmarks:
                pose = np.array([[p.x, p.y, p.z] for p in rp.pose_landmarks[0]], dtype=np.float32)
        return mains, pose


class DetecteurSimule:
    """Pour tester la chaîne sans modèle MediaPipe : points aléatoires reproductibles."""

    def fermer(self):
        pass

    def points_video(self, frame_bgr, ts_ms: int):
        return self.points(frame_bgr)

    def points(self, frame_bgr):
        rng = np.random.default_rng(int(frame_bgr.mean() * 1000))
        mains = {"Left": rng.random((21, 3), dtype=np.float32), "Right": rng.random((21, 3), dtype=np.float32)}
        if rng.random() < 0.2:
            mains["Left"] = None
        pose = rng.random((33, 3), dtype=np.float32)
        pose[11] = [0.4, 0.5, 0.0]
        pose[12] = [0.6, 0.5, 0.0]
        return mains, pose


def creer_detecteur(opts: dict, video: bool = False):
    if opts["simule"]:
        return DetecteurSimule()
    return DetecteurMediaPipe(Path(opts["modeles"]), opts["sans_pose"], video=video)


# --------------------------------------------------------------------------
# Traitement d'une vidéo
# --------------------------------------------------------------------------
def image_depuis_octets(data: bytes):
    """Décode une image JPEG/PNG envoyée par le navigateur (reconnaissance en direct)."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("image illisible")
    return img


def lire_images(chemin: Path, n: int):
    """Lit la vidéo et retourne n images réparties sur toute la durée (avec répétition si courte)."""
    cap = cv2.VideoCapture(str(chemin))
    if not cap.isOpened():
        raise IOError("vidéo illisible")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    voulus = np.linspace(0, max(total - 1, 0), n).round().astype(int) if total > 0 else None
    garde, k = {}, 0
    ensemble = set(voulus.tolist()) if voulus is not None else None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if ensemble is None or k in ensemble:
            garde[k] = f
        k += 1
    cap.release()
    if not garde:
        raise IOError("aucune image lue")
    dispo = np.array(sorted(garde))
    if voulus is None:
        voulus = np.linspace(0, k - 1, n).round().astype(int)
    # si certaines images voulues manquent (nombre d'images mal annoncé), on prend la plus proche
    return [garde[int(dispo[np.abs(dispo - v).argmin()])] for v in voulus]


def vecteur_image(mains, pose, ref):
    """Construit les 149 valeurs d'une image. ref = [centre_xy, echelle], mis à jour si la pose est vue."""
    if pose is not None:
        g, d = pose[11], pose[12]
        dist = float(np.hypot(g[0] - d[0], g[1] - d[1]))
        if dist > 0.05:
            ref[0] = np.array([(g[0] + d[0]) / 2, (g[1] + d[1]) / 2], dtype=np.float32)
            ref[1] = dist
    centre, echelle = ref

    def norm(arr):
        out = arr.copy()
        out[:, 0] = (out[:, 0] - centre[0]) / echelle
        out[:, 1] = (out[:, 1] - centre[1]) / echelle
        out[:, 2] = out[:, 2] / echelle
        return out.reshape(-1)

    v = np.zeros(NB_VALEURS, dtype=np.float32)
    pres = [0.0, 0.0]
    for i, cote in enumerate(("Left", "Right")):
        if mains[cote] is not None:
            v[i * 63:(i + 1) * 63] = norm(mains[cote])
            pres[i] = 1.0
    if pose is not None:
        v[126:126 + 3 * len(IDX_POSE)] = norm(pose[IDX_POSE])
    v[-2:] = pres
    return v


def traiter_video(det, chemin: Path, n: int):
    images = lire_images(chemin, n)
    ref = [np.array([0.5, 0.5], dtype=np.float32), 0.3]  # valeurs par défaut sans pose
    seq = np.zeros((n, NB_VALEURS), dtype=np.float32)
    for i, f in enumerate(images):
        mains, pose = det.points(f)
        seq[i] = vecteur_image(mains, pose, ref)
    return seq


def traiter_video_suivi(opts: dict, chemin: Path, n: int):
    """Mode suivi : toutes les images sont analysées dans l'ordre (les mains sont suivies),
    puis on garde n images réparties sur la durée. Un nouveau détecteur par vidéo remet le suivi à zéro."""
    cap = cv2.VideoCapture(str(chemin))
    if not cap.isOpened():
        raise IOError("vidéo illisible")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    det = creer_detecteur(opts, video=True)
    ref = [np.array([0.5, 0.5], dtype=np.float32), 0.3]
    vecteurs, k = [], 0
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            mains, pose = det.points_video(f, int(k * 1000 / fps))
            vecteurs.append(vecteur_image(mains, pose, ref))
            k += 1
    finally:
        cap.release()
        det.fermer()
    if not vecteurs:
        raise IOError("aucune image lue")
    idx = np.linspace(0, len(vecteurs) - 1, n).round().astype(int)
    return np.stack([vecteurs[i] for i in idx])


# --------------------------------------------------------------------------
# Multiprocessus
# --------------------------------------------------------------------------
_DET = None
_OPTS = None


def _init(opts):
    global _DET, _OPTS
    cv2.setNumThreads(1)
    _OPTS = opts
    _DET = None if opts["suivi"] else creer_detecteur(opts)


def _travail(tache):
    video, chemin_video, chemin_npy = tache
    try:
        if _OPTS["suivi"]:
            seq = traiter_video_suivi(_OPTS, Path(chemin_video), _OPTS["images"])
        else:
            seq = traiter_video(_DET, Path(chemin_video), _OPTS["images"])
        np.save(chemin_npy, seq)
        return video, True, "", float(seq[:, -2].mean()), float(seq[:, -1].mean())
    except Exception as e:
        return video, False, f"{type(e).__name__}: {e}", 0.0, 0.0


def assurer_modeles(dossier: Path, sans_pose: bool):
    dossier.mkdir(exist_ok=True)
    besoin = [("hand_landmarker.task", HAND_URL)]
    if not sans_pose:
        besoin.append(("pose_landmarker_lite.task", POSE_URL))
    for nom, url in besoin:
        cible = dossier / nom
        if cible.exists() and cible.stat().st_size > 100_000:
            continue
        print(f"Téléchargement du modèle {nom} ...")
        try:
            urllib.request.urlretrieve(url, cible)
        except Exception as e:
            print(f"ECHEC : {e}")
            print(f"Télécharge ce fichier à la main : {url}")
            print(f"et mets-le dans le dossier '{dossier}' sous le nom '{nom}'.")
            if nom.startswith("pose"):
                print("Sinon, relance avec --sans-pose (qualité moindre, sans repère des épaules).")
            sys.exit(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dossier", default="WLASL")
    p.add_argument("--images", type=int, default=32, help="nombre d'images par vidéo")
    p.add_argument("--workers", type=int, default=1, help="nombre de processus")
    p.add_argument("--limite", type=int, default=0, help="ne traiter que N vidéos (test)")
    p.add_argument("--modeles", default="modeles")
    p.add_argument("--sans-pose", action="store_true", help="n'utiliser que les mains")
    p.add_argument("--simule", action="store_true", help="faux détecteur, pour tester la chaîne")
    p.add_argument("--suivi", action="store_true",
                   help="expérience : suivre les mains d'une image à l'autre (écrit dans keypoints_suivi)")
    p.add_argument("--top-mots", type=int, default=0,
                   help="ne traiter que les N mots les plus fréquents de labels.csv (même choix que entrainer_svm.py)")
    p.add_argument("--min-videos", type=int, default=6, help="vidéos minimum par mot, avec --top-mots")
    a = p.parse_args()

    racine = Path(a.dossier)
    with open(racine / "labels.csv", encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    if a.top_mots:
        compte = Counter(r["mot"] for r in lignes)
        gardes = {m for m, n in compte.most_common() if n >= a.min_videos}
        gardes = {m for m, _ in compte.most_common() if m in gardes}
        gardes = set(list(m for m, n in compte.most_common() if n >= a.min_videos)[: a.top_mots])
        lignes = [r for r in lignes if r["mot"] in gardes]
        print(f"--top-mots : {len(gardes)} mots, {len(lignes)} vidéos.")
    suffixe = "_suivi" if a.suivi else ""
    sortie = racine / f"keypoints{suffixe}"
    sortie.mkdir(exist_ok=True)

    taches = []
    for r in lignes:
        npy = sortie / f"{r['video']}.npy"
        if not npy.exists():
            taches.append((r["video"], str(racine / r["chemin"]), str(npy)))
    deja = len(lignes) - len(taches)
    if a.limite:
        taches = taches[: a.limite]
    print(f"{len(lignes)} vidéos dans labels.csv, {deja} déjà traitées, {len(taches)} à traiter.")
    if not taches:
        return

    if not a.simule:
        assurer_modeles(Path(a.modeles), a.sans_pose)
    opts = {"images": a.images, "modeles": a.modeles, "sans_pose": a.sans_pose, "simule": a.simule, "suivi": a.suivi}

    chemin_resume = racine / f"resume_extraction{suffixe}.csv"
    nouveau = not chemin_resume.exists()
    fres = open(chemin_resume, "a", newline="", encoding="utf-8")
    wres = csv.writer(fres)
    if nouveau:
        wres.writerow(["video", "taux_main_gauche", "taux_main_droite"])
    ferr = open(racine / f"erreurs_extraction{suffixe}.txt", "a", encoding="utf-8")

    debut, faits, erreurs = time.time(), 0, 0

    def suivre(res):
        nonlocal faits, erreurs
        video, ok, msg, tg, td = res
        faits += 1
        if ok:
            wres.writerow([video, round(tg, 3), round(td, 3)])
        else:
            erreurs += 1
            ferr.write(f"{video}\t{msg}\n")
        if faits % 25 == 0 or faits == len(taches):
            ecoule = time.time() - debut
            reste = ecoule / faits * (len(taches) - faits)
            print(f"{faits}/{len(taches)} | erreurs : {erreurs} | écoulé {ecoule/60:.1f} min | reste ~{reste/60:.1f} min", flush=True)
            fres.flush()
            ferr.flush()

    try:
        if a.workers <= 1:
            _init(opts)
            for t in taches:
                suivre(_travail(t))
        else:
            with mp_proc.Pool(a.workers, initializer=_init, initargs=(opts,)) as pool:
                for res in pool.imap_unordered(_travail, taches, chunksize=2):
                    suivre(res)
    except KeyboardInterrupt:
        print("Interrompu. Relance la commande pour reprendre là où tu t'es arrêté.")
    finally:
        fres.close()
        ferr.close()
    print(f"Terminé : {faits - erreurs} réussies, {erreurs} erreurs. Fichiers dans '{sortie}'.")


if __name__ == "__main__":
    main()
