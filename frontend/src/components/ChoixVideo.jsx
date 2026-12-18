import { useEffect, useRef, useState } from "react";
import { BASE } from "../api.js";
import { Mot, Statut } from "./Commun.jsx";
import Icone from "./Icones.jsx";

function urlDirect() {
  const u = new URL(BASE.replace(/\/$/, "") + "/reconnaitre/direct", window.location.origin);
  u.protocol = u.protocol === "https:" ? "wss:" : "ws:";
  return u.toString();
}

// Permet d'envoyer une vidéo : par fichier, clip webcam, ou reconnaissance en direct.
export default function ChoixVideo({ onFichier, occupe, duree = 3, libelle = "Envoyer", onDirect }) {
  const [mode, setMode] = useState(onDirect ? "direct" : "fichier");
  const [fichier, setFichier] = useState(null);
  const [apercu, setApercu] = useState(null);

  useEffect(() => {
    if (!fichier) return setApercu(null);
    const u = URL.createObjectURL(fichier);
    setApercu(u);
    return () => URL.revokeObjectURL(u);
  }, [fichier]);

  return (
    <div className="scene">
      <div className={"segments" + (onDirect ? " segments-3" : "")} role="tablist" aria-label="Source de la vidéo">
        <button role="tab" aria-selected={mode === "fichier"} className={mode === "fichier" ? "actif" : ""} onClick={() => setMode("fichier")}><Icone nom="envoyer" taille={18} /> Fichier</button>
        <button role="tab" aria-selected={mode === "webcam"} className={mode === "webcam" ? "actif" : ""} onClick={() => setMode("webcam")}><Icone nom="camera" taille={18} /> Clip</button>
        {onDirect && (
          <button role="tab" aria-selected={mode === "direct"} className={mode === "direct" ? "actif" : ""} onClick={() => setMode("direct")}><Icone nom="ok" taille={18} /> En direct</button>
        )}
      </div>

      {mode === "fichier" && (
        <label className="depot">
          <Icone nom="envoyer" taille={30} />
          <strong>{fichier ? fichier.name : "Choisis une vidéo"}</strong>
          <span className="petit muet">mp4, mov, webm ou avi, 50 Mo maximum</span>
          <input type="file" accept="video/*" onChange={(e) => setFichier(e.target.files[0] || null)} />
        </label>
      )}
      {mode === "webcam" && <Webcam duree={duree} onClip={setFichier} />}
      {mode === "direct" && <DirectWebcam onResultat={onDirect} />}

      {mode !== "direct" && apercu && <video className="video" src={apercu} controls playsInline muted />}

      {mode !== "direct" && (
        <button className="btn btn-grand" disabled={!fichier || occupe} onClick={() => onFichier(fichier)}>
          {occupe ? "Analyse en cours…" : libelle}
        </button>
      )}
      <p className="petit muet note-vie-privee">
        {mode === "direct"
          ? "Les images partent au fur et à mesure, ne sont pas enregistrées, et n'alimentent pas l'historique."
          : "La vidéo est envoyée au serveur pour l'analyse, puis supprimée juste après. Seuls le mot proposé, la confiance et la date sont gardés."}
      </p>
    </div>
  );
}

function Webcam({ duree, onClip }) {
  const videoRef = useRef(null);
  const flux = useRef(null);
  const [etat, setEtat] = useState("arret"); // arret | pret | compte | enregistre
  const [reste, setReste] = useState(0);
  const [erreur, setErreur] = useState(null);

  useEffect(() => () => arreter(), []);

  function arreter() {
    flux.current?.getTracks().forEach((t) => t.stop());
    flux.current = null;
  }

  async function ouvrir() {
    setErreur(null);
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      return setErreur("Ce navigateur ne permet pas l'enregistrement webcam. Utilise l'onglet Fichier.");
    }
    try {
      flux.current = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
      videoRef.current.srcObject = flux.current;
      await videoRef.current.play();
      setEtat("pret");
    } catch {
      setErreur("Caméra refusée ou introuvable. Autorise-la dans le navigateur, ou utilise l'onglet Fichier.");
    }
  }

  function lancer() {
    setEtat("compte");
    let n = 3;
    setReste(n);
    const t = setInterval(() => {
      n -= 1;
      setReste(n);
      if (n <= 0) {
        clearInterval(t);
        enregistrer();
      }
    }, 1000);
  }

  function enregistrer() {
    const types = ["video/webm;codecs=vp9", "video/webm", "video/mp4"];
    const mime = types.find((t) => MediaRecorder.isTypeSupported(t)) || "";
    const rec = new MediaRecorder(flux.current, mime ? { mimeType: mime } : undefined);
    const morceaux = [];
    rec.ondataavailable = (e) => e.data.size && morceaux.push(e.data);
    rec.onstop = () => {
      const type = rec.mimeType || mime || "video/webm";
      const ext = type.includes("mp4") ? "mp4" : "webm";
      onClip(new File([new Blob(morceaux, { type })], `clip.${ext}`, { type }));
      setEtat("pret");
    };
    rec.start();
    setEtat("enregistre");
    setReste(duree);
    let n = duree;
    const t = setInterval(() => {
      n -= 1;
      setReste(n);
      if (n <= 0) {
        clearInterval(t);
        rec.stop();
      }
    }, 1000);
  }

  return (
    <div className="webcam">
      <video ref={videoRef} className="video miroir" muted playsInline style={{ display: etat === "arret" ? "none" : "block" }} />
      {erreur && <p className="alerte alerte-rouge" role="alert">{erreur}</p>}
      {etat === "arret" && (
        <>
          <p className="petit muet">Ta caméra ne sert qu'à filmer un clip de {duree} secondes. Rien n'est enregistré avant que tu appuies sur le bouton.</p>
          <button className="btn btn-sec" onClick={ouvrir}>Activer la caméra</button>
        </>
      )}
      {etat === "pret" && <button className="btn btn-sec" onClick={lancer}>Filmer ({duree} s)</button>}
      {etat === "compte" && <p className="gros" role="status">Prépare-toi… {reste}</p>}
      {etat === "enregistre" && <p className="gros rouge enreg" role="status"><i className="point-enreg" /> Enregistrement… {reste}</p>}
      <p className="petit muet">Place tes mains bien visibles, avec une bonne lumière.</p>
    </div>
  );
}

function DirectWebcam({ onResultat }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const flux = useRef(null);
  const wsRef = useRef(null);
  const [etat, setEtat] = useState("arret");
  const [erreur, setErreur] = useState(null);
  const [live, setLive] = useState(false);
  const [courant, setCourant] = useState(null);
  const envoi = useRef(false);

  useEffect(() => () => fermer(), []);

  function fermer() {
    flux.current?.getTracks().forEach((t) => t.stop());
    flux.current = null;
    try { wsRef.current?.close(); } catch { /* déjà fermé */ }
    wsRef.current = null;
    setLive(false);
    setEtat("arret");
  }

  async function ouvrir() {
    setErreur(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      return setErreur("Ce navigateur ne permet pas la webcam. Utilise l'onglet Fichier.");
    }
    try {
      flux.current = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
      videoRef.current.srcObject = flux.current;
      await videoRef.current.play();
      const ws = new WebSocket(urlDirect());
      ws.binaryType = "arraybuffer";
      ws.onmessage = (e) => {
        try {
          const j = JSON.parse(e.data);
          if (j.erreur) setErreur(j.erreur);
          else {
            setCourant(j);
            onResultat?.(j);
          }
        } catch { /* message non JSON */ }
      };
      ws.onerror = () => setErreur("Impossible de joindre le flux de reconnaissance. Vérifie que l'API tourne.");
      ws.onopen = () => { setLive(true); setEtat("live"); };
      wsRef.current = ws;
    } catch {
      setErreur("Caméra refusée ou introuvable.");
    }
  }

  useEffect(() => {
    if (etat !== "live") return;
    let stop = false;
    const boucle = () => {
      if (stop) return;
      const v = videoRef.current, c = canvasRef.current, ws = wsRef.current;
      if (!envoi.current && v && c && ws && ws.readyState === 1 && document.visibilityState === "visible" && v.readyState >= 2) {
        envoi.current = true;
        c.width = 320;
        c.height = 240;
        c.getContext("2d").drawImage(v, 0, 0, 320, 240);
        c.toBlob((b) => {
          if (!b || stop || ws.readyState !== 1) {
            envoi.current = false;
            return;
          }
          b.arrayBuffer().then((buf) => {
            if (ws.readyState === 1) ws.send(buf);
            envoi.current = false;
          }).catch(() => { envoi.current = false; });
        }, "image/jpeg", 0.6);
      }
      setTimeout(boucle, 80);
    };
    boucle();
    return () => { stop = true; };
  }, [etat]);

  return (
    <div className="webcam">
      <div className="direct-cadre">
        <video ref={videoRef} className="video miroir" muted playsInline style={{ display: etat === "arret" ? "none" : "block" }} />
        {live && <span className="direct-badge" role="status">En direct</span>}
        {courant?.predictions?.[0] && (
          <div className={"direct-mot direct-" + courant.statut} role="status">
            <Statut statut={courant.statut} />
            <strong><Mot s={courant.predictions[0]} /></strong>
            <span>{Math.round(courant.predictions[0].confiance * 100)} %</span>
          </div>
        )}
      </div>
      <canvas ref={canvasRef} hidden />
      {erreur && <p className="alerte alerte-rouge" role="alert">{erreur}</p>}
      {etat === "arret" ? (
        <>
          <p className="petit muet">La caméra reste ouverte : le modèle propose un mot en continu, sans appuyer sur Envoyer.</p>
          <button className="btn btn-sec" onClick={ouvrir}>Démarrer la reconnaissance en direct</button>
        </>
      ) : (
        <button className="btn btn-sec" onClick={fermer}>Arrêter</button>
      )}
      <p className="petit muet">Garde le signe 1 à 2 secondes, mains bien visibles.</p>
    </div>
  );
}
