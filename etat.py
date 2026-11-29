"""SIGNLangage : objets partagés par les routes (remplis au démarrage de l'API)."""
from pathlib import Path

from bd import reglage

etat = {}  # reconnaisseur, assistant, coach


def dossier_wlasl() -> Path:
    return Path(reglage("WLASL", "WLASL"))


def dossier_contributions() -> Path:
    d = Path(reglage("DOSSIER_CONTRIB", "contributions_videos"))
    d.mkdir(parents=True, exist_ok=True)
    return d
