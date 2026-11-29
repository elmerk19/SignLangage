def test_geste_rejoue_les_points(client):
    fiche = client.get("/signes/doctor").json()
    vid = fiche["videos"][0].rsplit("/", 1)[1]
    r = client.get(f"/geste/{vid}")
    assert r.status_code == 200, r.text
    g = r.json()
    assert g["images"] == 32
    assert len(g["main_gauche"]) == 32 and len(g["main_gauche"][0]) == 21 and len(g["main_gauche"][0][0]) == 2
    assert len(g["pose"][0]) == 7
    assert len(g["visible_gauche"]) == 32


def test_geste_inconnu_404(client):
    assert client.get("/geste/inexistant").status_code == 404
    assert client.get("/geste/..%2F..%2Fetc").status_code == 404
