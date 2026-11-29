"""SIGNLangage : analyse d'une vidéo envoyée (vérifications, reconnaissance, statut lisible)."""
import os
import tempfile

from fastapi import HTTPException

from etat import etat
from fichiers import lire_televersement, verifier_video

MESSAGE_INCERTAIN = ("Nous ne pouvons pas garantir la signification de ce signe. Il peut ne pas faire partie des signes pris en "
                     "charge, ou la vidéo peut être difficile à analyser. Voici quelques signes connus qui semblent similaires.")


def analyser(upload, top: int = 3, avec_sequence: bool = False) -> dict:
    """Valide le fichier (taille, type réel), lance la reconnaissance, supprime le fichier temporaire."""
    contenu = lire_televersement(upload)
    suffixe = verifier_video(contenu, upload.filename)
    with tempfile.NamedTemporaryFile(suffix=suffixe, delete=False) as f:
        f.write(contenu)
        chemin = f.name
    try:
        return etat["reconnaisseur"].reconnaitre(chemin, top=top, avec_sequence=avec_sequence)
    except (OSError, ValueError):
        raise HTTPException(422, "Impossible de lire cette vidéo (fichier abîmé ou codec non pris en charge).")
    finally:
        os.unlink(chemin)


def ajouter_statut(res: dict) -> dict:
    """Ajoute statut (reconnu / incertain / video_inexploitable), message et pistes.
    La traduction ne doit être présentée comme sûre que si statut == « reconnu »."""
    p = res["predictions"]
    if res.get("avertissement"):
        res.update(statut="video_inexploitable", message=res["avertissement"], pistes=[])
    elif res["incertain"]:
        res.update(statut="incertain", message=MESSAGE_INCERTAIN, pistes=p)
    else:
        res.update(statut="reconnu", message="Signe reconnu avec une confiance suffisante (résultat indicatif).", pistes=p[1:])
    res["traduction_affichable"] = res["statut"] == "reconnu"
    return res
