"""SIGNLangage : vérification du type réel d'un fichier vidéo (on ne se fie pas à l'extension)."""
from fastapi import HTTPException

TAILLE_MAX = 50 * 1024 * 1024  # 50 Mo


def lire_televersement(fichier, taille_max: int = TAILLE_MAX) -> bytes:
    """Lit un UploadFile en refusant les fichiers vides (400) ou trop lourds (413)."""
    contenu = fichier.file.read(taille_max + 1)
    if not contenu:
        raise HTTPException(400, "Fichier vide.")
    if len(contenu) > taille_max:
        raise HTTPException(413, f"Fichier trop lourd ({taille_max // (1024 * 1024)} Mo maximum).")
    return contenu


def verifier_video(contenu: bytes, nom: str | None) -> str:
    """Vérifie que le contenu ressemble à une vidéo (signature du format). Retourne l'extension à utiliser.
    Refuse avec 415 les textes, images, PDF, etc., même renommés en .mp4."""
    d = contenu[:16]
    if d[4:8] in (b"ftyp", b"moov", b"mdat", b"free", b"wide", b"skip"):
        suffixe = ".mov" if d[8:12] == b"qt  " else ".mp4"
    elif d[:4] == b"\x1a\x45\xdf\xa3":
        suffixe = ".webm"
    elif d[:4] == b"RIFF" and d[8:12] == b"AVI ":
        suffixe = ".avi"
    else:
        raise HTTPException(415, "Ce fichier n'est pas une vidéo reconnue (formats acceptés : mp4, mov, webm, mkv, avi).")
    return suffixe
