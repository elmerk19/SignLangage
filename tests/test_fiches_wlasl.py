import csv
import subprocess
import sys
from pathlib import Path

RACINE = Path(__file__).parent.parent


def test_creer_fiches_prend_tous_les_mots_wlasl(tmp_path):
    (tmp_path / "W").mkdir()
    (tmp_path / "W" / "labels.csv").write_text("video,mot,tags,chemin\n1,apple,,d/1.mp4\n2,zzzmot,,d/2.mp4\n3,apple,,d/3.mp4\n", encoding="utf-8")
    sortie = tmp_path / "f.csv"
    r = subprocess.run([sys.executable, str(RACINE / "creer_fiches.py"), "--wlasl", str(tmp_path / "W"),
                        "--dictionnaire", str(tmp_path / "aucun.csv"), "--sortie", str(sortie)], capture_output=True, text=True, cwd=RACINE)
    assert r.returncode == 0, r.stderr
    lignes = {x["mot_en"]: x for x in csv.DictReader(open(sortie, encoding="utf-8-sig"))}
    assert set(lignes) == {"apple", "zzzmot"}
    assert lignes["zzzmot"]["categorie"] == "non_classe" and lignes["zzzmot"]["statut"] == "a_valider"
