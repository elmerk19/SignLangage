import { useEffect, useRef, useState } from "react";
import { requete } from "../api.js";

// Liaisons des 21 points d'une main (modèle MediaPipe)
const MAIN = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
// pose : 0 nez, 1 épaule g., 2 épaule d., 3 coude g., 4 coude d., 5 poignet g., 6 poignet d.
const CORPS = [[1,2],[1,3],[3,5],[2,4],[4,6]];

function couleur(nom, defaut) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(nom).trim();
  return v || defaut;
}

// Rejoue un geste à partir des points enregistrés. Pas de visage, pas de vidéo : juste un squelette.
export default function Geste({ chemin }) {
  const id = chemin.split("/").pop();
  const [g, setG] = useState(null);
  const [erreur, setErreur] = useState(false);
  const [lecture, setLecture] = useState(true);
  const [vitesse, setVitesse] = useState(1);
  const [image, setImage] = useState(0);
  const canvas = useRef(null);

  useEffect(() => {
    let actif = true;
    setG(null);
    setErreur(false);
    requete("/geste/" + encodeURIComponent(id)).then((d) => actif && setG(d)).catch(() => actif && setErreur(true));
    return () => { actif = false; };
  }, [id]);

  useEffect(() => {
    if (!g || !lecture) return;
    const t = setInterval(() => setImage((i) => (i + 1) % g.images), 100 / vitesse);
    return () => clearInterval(t);
  }, [g, lecture, vitesse]);

  useEffect(() => {
    if (!g || !canvas.current) return;
    const c = canvas.current;
    const ctx = c.getContext("2d");
    const W = c.width, H = c.height, S = W / 4.8;
    const p = ([x, y]) => [W / 2 + x * S, (y + 2.2) * S];
    const corps = couleur("--muet", "#667"), accent = couleur("--accent", "#1b6a89"), orange = couleur("--orange", "#955400");
    ctx.clearRect(0, 0, W, H);
    ctx.lineCap = "round";
    const pose = g.pose[image];
    ctx.strokeStyle = corps; ctx.lineWidth = 5;
    CORPS.forEach(([a, b]) => { ctx.beginPath(); ctx.moveTo(...p(pose[a])); ctx.lineTo(...p(pose[b])); ctx.stroke(); });
    ctx.fillStyle = corps; ctx.beginPath(); ctx.arc(...p(pose[0]), 14, 0, 7); ctx.fill();
    const main = (pts, visible, teinte) => {
      ctx.globalAlpha = visible ? 1 : 0.3;
      ctx.strokeStyle = teinte; ctx.lineWidth = 2.5;
      MAIN.forEach(([a, b]) => { ctx.beginPath(); ctx.moveTo(...p(pts[a])); ctx.lineTo(...p(pts[b])); ctx.stroke(); });
      ctx.fillStyle = teinte;
      pts.forEach((q) => { ctx.beginPath(); ctx.arc(...p(q), 3, 0, 7); ctx.fill(); });
      ctx.globalAlpha = 1;
    };
    main(g.main_gauche[image], g.visible_gauche[image], accent);
    main(g.main_droite[image], g.visible_droite[image], orange);
  }, [g, image]);

  if (erreur) return <p className="petit muet">Pas de squelette pour cette vidéo.</p>;
  if (!g) return <p className="petit muet">Chargement du geste…</p>;
  return (
    <div className="geste">
      <canvas ref={canvas} width={360} height={360} role="img" aria-label="Squelette animé du geste : tête, épaules, bras et mains" />
      <div className="ligne">
        <button className="btn btn-sec btn-petit" onClick={() => setLecture(!lecture)}>{lecture ? "Pause" : "Lecture"}</button>
        <label className="petit">Vitesse
          <select value={vitesse} onChange={(e) => setVitesse(Number(e.target.value))} aria-label="Vitesse" style={{ width: "auto", marginLeft: 6 }}>
            <option value={0.25}>×0,25</option><option value={0.5}>×0,5</option><option value={1}>×1</option>
          </select>
        </label>
        <input type="range" min="0" max={g.images - 1} value={image} onChange={(e) => { setLecture(false); setImage(Number(e.target.value)); }} aria-label="Image" style={{ flex: 1, minWidth: 100 }} />
      </div>
      <p className="petit muet">Une main en bleu, l'autre en orange (pâle quand elle n'est pas détectée). Rejoué à partir des points enregistrés, sans visage.</p>
    </div>
  );
}
