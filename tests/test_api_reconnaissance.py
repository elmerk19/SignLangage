"""Reconnaissance : état de l'API, codes HTTP, fichiers invalides, historique."""


def test_sante(client):
    r = client.get("/sante")
    assert r.status_code == 200
    j = r.json()
    assert j["application"] == "SIGNLangage" and j["mots"] == 12 and j["detecteur_simule"] is True
    assert j["assistant"]["passages"] >= 12


def test_mots_avec_traductions(client):
    mots = {m["mot"]: m for m in client.get("/mots").json()}
    assert len(mots) == 12
    assert mots["doctor"]["fr"] == "médecin" and mots["doctor"]["ar"]


def test_reconnaitre_visiteur(client, envoyer):
    r = envoyer("/reconnaitre")
    assert r.status_code == 200, r.text
    j = r.json()
    assert len(j["predictions"]) == 3
    assert j["statut"] in ("reconnu", "incertain", "video_inexploitable")
    assert j["traduction_affichable"] == (j["statut"] == "reconnu")
    assert "_sequence" not in j
    assert all(0 <= p["confiance"] <= 1 for p in j["predictions"])


def test_fichier_texte_refuse(envoyer):
    assert envoyer("/reconnaitre", contenu=b"ceci n'est pas une video", nom="faux.txt").status_code == 415
    assert envoyer("/reconnaitre", contenu=b"ceci n'est pas une video", nom="faux.mp4").status_code == 415  # renommé


def test_fichier_vide_et_champ_manquant(client, envoyer):
    assert envoyer("/reconnaitre", contenu=b"").status_code == 400
    assert client.post("/reconnaitre").status_code == 422


def test_video_abimee_donne_422(envoyer):
    faux = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 200  # signature mp4 valide, contenu inutilisable
    assert envoyer("/reconnaitre", contenu=faux).status_code == 422


def test_route_inconnue_et_mauvaise_methode(client):
    assert client.get("/reconnaitres").status_code == 404
    assert client.get("/reconnaitre").status_code == 405


def test_historique_prive(client, envoyer, utilisateur):
    assert client.get("/historique").status_code == 401  # visiteur
    h = utilisateur("eleve")
    assert envoyer("/reconnaitre", headers=h).status_code == 200
    lignes = client.get("/historique", headers=h).json()
    assert len(lignes) == 1 and lignes[0]["fichier"] == "test.mp4"
    assert client.get("/historique?tous=true", headers=h).status_code == 403
    assert client.delete("/historique", headers=h).status_code == 204
    assert client.get("/historique", headers=h).json() == []


def test_visiteur_non_identifiable_dans_historique(client, envoyer, utilisateur):
    envoyer("/reconnaitre")
    admin = utilisateur("chef", role="admin")
    lignes = client.get("/historique?tous=true", headers=admin).json()
    assert len(lignes) == 1 and lignes[0]["user_id"] is None and lignes[0]["fichier"] is None


def test_reconnaissance_en_direct(client):
    import cv2
    import numpy as np

    ok, buf = cv2.imencode(".jpg", np.zeros((72, 96, 3), dtype=np.uint8))
    assert ok
    jpeg = buf.tobytes()
    with client.websocket_connect("/reconnaitre/direct") as ws:
        for _ in range(16):
            ws.send_bytes(jpeg)
        recu = ws.receive_json()
        assert "predictions" in recu and recu["statut"] in ("reconnu", "incertain", "video_inexploitable")


def test_documentation_openapi(client):
    r = client.get("/openapi.json")
    assert r.status_code == 200 and r.json()["info"]["title"] == "SIGNLangage"
    chemins = set(r.json()["paths"])
    assert {"/reconnaitre", "/assistant", "/auth/login", "/quiz", "/signes", "/exercice", "/contributions"} <= chemins
