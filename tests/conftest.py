"""Fixtures des tests SIGNLangage : un petit environnement complet, créé dans un dossier temporaire.

Rien n'est lu dans tes vraies données : modèle aléatoire, fausses vidéos, faux points clés, détecteur simulé.
Lancer : python -m pytest tests -q        (depuis le dossier du projet)
"""
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

MOTS = ["doctor", "computer", "candy", "cold", "hot", "help", "drink", "book", "yes", "no", "family", "water"]


def _faire_video(chemin: Path, images: int = 12):
    import cv2

    w = cv2.VideoWriter(str(chemin), cv2.VideoWriter_fourcc(*"mp4v"), 10, (96, 72))
    rng = np.random.default_rng(1)
    for _ in range(images):
        w.write(rng.integers(0, 255, (72, 96, 3), dtype=np.uint8))
    w.release()


@pytest.fixture(scope="session")
def donnees(tmp_path_factory):
    """Dossier avec modèle, dictionnaire, fiches, labels, points clés, vidéos et documents."""
    import torch

    from creer_fiches import EXTRA, INFOS, LEXIQUE
    from entrainer_gru import ModeleGRU

    d = tmp_path_factory.mktemp("signlangage")
    wlasl = d / "WLASL"
    (wlasl / "data").mkdir(parents=True)
    (wlasl / "keypoints").mkdir()
    video_modele = d / "video_test.mp4"
    _faire_video(video_modele)
    rng = np.random.default_rng(0)
    lignes = []
    for i, mot in enumerate(MOTS):
        for k in range(6):
            vid = f"{i * 10 + k:05d}"
            shutil.copy(video_modele, wlasl / "data" / f"{vid}.mp4")
            seq = rng.normal(0, 0.3, (32, 149)).astype(np.float32)
            seq[:, 147:] = 1.0
            np.save(wlasl / "keypoints" / f"{vid}.npy", seq)
            lignes.append({"video": vid, "mot": mot, "tags": "", "chemin": f"data/{vid}.mp4"})
    with open(wlasl / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video", "mot", "tags", "chemin"])
        w.writeheader()
        w.writerows(lignes)

    lexique = {**LEXIQUE, **EXTRA}
    with open(d / "fiches.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["mot_en", "mot_fr", "mot_ar", "definition_fr", "categorie", "niveau", "langue", "statut", "source", "note"])
        w.writeheader()
        for m in MOTS:
            defi, cat, niv = INFOS[m]
            w.writerow({"mot_en": m, "mot_fr": lexique[m][0], "mot_ar": lexique[m][1], "definition_fr": defi, "categorie": cat,
                        "niveau": niv, "langue": "ASL", "statut": "a_valider", "source": "test", "note": ""})
    with open(d / "dictionnaire.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["mot_en", "mot_fr", "mot_ar"])
        w.writeheader()
        for m in MOTS:
            w.writerow({"mot_en": m, "mot_fr": lexique[m][0], "mot_ar": lexique[m][1]})

    torch.manual_seed(0)
    modele = ModeleGRU(149, 16, len(MOTS), 1, 0.3, False)
    torch.save({"etat": modele.state_dict(), "classes": sorted(MOTS),
                "normalisation": {"lo": np.full(149, -1.0), "hi": np.full(149, 1.0), "mu": np.zeros(149), "sd": np.ones(149)},
                "config": {"cachee": 16, "couches": 1, "dropout": 0.3, "bi": False, "remplir": True, "images": 32, "entree": 149}},
               d / "modele_gru.pt")
    shutil.copytree(RACINE / "docs", d / "docs")
    return d


@pytest.fixture
def client(donnees, tmp_path, monkeypatch):
    """Une API neuve (base de données vide) pour chaque test."""
    from fastapi.testclient import TestClient

    for nom, val in {"MODELE": donnees / "modele_gru.pt", "DICT": donnees / "dictionnaire.csv", "FICHES": donnees / "fiches.csv",
                     "WLASL": donnees / "WLASL", "DOCS": donnees / "docs", "BASE": tmp_path / "test.db",
                     "DOSSIER_CONTRIB": tmp_path / "contrib", "SIMULE": "1", "SECRET": "secret-de-test-assez-long-pour-hs256-0123456789",
                     "RAG_SEUIL_FICHIER": tmp_path / "aucun.json", "LLM": "aucun", "EMBED": "tfidf",
                     "RAG_INDEX": tmp_path / "rag_index"}.items():
        monkeypatch.setenv("SIGNLANGAGE_" + nom, str(val))
    monkeypatch.chdir(tmp_path)
    import api

    with TestClient(api.app) as c:
        c.video_test = donnees / "video_test.mp4"
        yield c


@pytest.fixture
def video(donnees):
    return donnees / "video_test.mp4"


@pytest.fixture
def envoyer(client, video):
    """Envoie la vidéo de test sur une route : envoyer("/reconnaitre", headers=..., mot_cible="doctor")."""
    def f(route, headers=None, contenu=None, nom="test.mp4", champ="video", **data):
        if contenu is None:
            contenu = video.read_bytes()
        return client.post(route, files={champ: (nom, contenu, "video/mp4")}, data=data, headers=headers or {})
    return f


@pytest.fixture
def utilisateur(client):
    """Fabrique un compte et renvoie ses en-têtes d'authentification."""
    def creer(pseudo="eleve", role="apprenant"):
        r = client.post("/auth/register", json={"pseudo": pseudo, "email": f"{pseudo}@test.ma", "mot_de_passe": "motdepasse1"})
        assert r.status_code == 201, r.text
        if role != "apprenant":
            from bd import connexion

            with connexion() as c:
                c.execute("UPDATE users SET role = ? WHERE pseudo = ?", (role, pseudo))
            r = client.post("/auth/login", data={"username": pseudo, "password": "motdepasse1"})
        return {"Authorization": "Bearer " + r.json()["access_token"]}
    return creer
