"""Tests unitaires : mots de passe, DTW, découpage de texte, vérification des fichiers vidéo."""
import numpy as np
import pytest
from fastapi import HTTPException

from coach import dtw
from fichiers import verifier_video
from rag import decouper
from securite import hacher, verifier


def test_mot_de_passe_hache_et_verifie():
    h = hacher("motdepasse1")
    assert "motdepasse1" not in h
    assert verifier("motdepasse1", h)
    assert not verifier("autre-mot", h)
    assert hacher("motdepasse1") != h  # sel aléatoire


def test_dtw_identique_nul_et_decalage_plus_proche_que_different():
    rng = np.random.default_rng(0)
    base = np.cumsum(rng.normal(0, 1, (32, 6)), axis=0)
    decale = np.vstack([base[:1].repeat(4, axis=0), base[:-4]])  # même geste, un peu plus tard
    autre = np.cumsum(rng.normal(0, 1, (32, 6)), axis=0)
    assert dtw(base, base) == pytest.approx(0.0)
    assert dtw(base, decale) < dtw(base, autre)
    assert dtw(base, autre) == pytest.approx(dtw(autre, base))


def test_charger_mots_zero_prend_tout(tmp_path):
    import csv

    from entrainer_svm import charger

    racine = tmp_path / "WLASL"
    (racine / "keypoints").mkdir(parents=True)
    np.save(racine / "keypoints" / "a.npy", np.zeros((32, 149), np.float32))
    np.save(racine / "keypoints" / "b.npy", np.zeros((32, 149), np.float32))
    np.save(racine / "keypoints" / "c.npy", np.zeros((32, 149), np.float32))
    with open(racine / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video", "mot", "tags", "chemin"])
        w.writeheader()
        w.writerow({"video": "a", "mot": "hello", "tags": "", "chemin": "a.mp4"})
        w.writerow({"video": "b", "mot": "hello", "tags": "", "chemin": "b.mp4"})
        w.writerow({"video": "c", "mot": "world", "tags": "", "chemin": "c.mp4"})
    _, mots = charger(racine, 0, 1)
    assert set(mots) == {"hello", "world"}


def test_decouper_garde_les_paragraphes():
    texte = "\n\n".join(f"Paragraphe numéro {i}. " + "mot " * 30 for i in range(8))
    morceaux = decouper(texte, taille=300)
    assert len(morceaux) > 1
    assert all("Paragraphe numéro" in m for m in morceaux)


@pytest.mark.parametrize("contenu", [b"bonjour ceci est du texte", b"\x89PNG\r\n\x1a\n" + b"0" * 20, b"%PDF-1.4 fichier", b"\xff\xd8\xff\xe0" + b"0" * 20])
def test_fichiers_non_video_refuses(contenu):
    with pytest.raises(HTTPException) as e:
        verifier_video(contenu, "faux.mp4")  # même renommé en .mp4
    assert e.value.status_code == 415


def test_signatures_video_acceptees():
    assert verifier_video(b"\x00\x00\x00\x18ftypmp42" + b"0" * 8, "a.mp4") == ".mp4"
    assert verifier_video(b"\x1a\x45\xdf\xa3" + b"0" * 12, "a.webm") == ".webm"
    assert verifier_video(b"RIFF\x00\x00\x00\x00AVI LIST", "a.avi") == ".avi"
