import { useEffect, useRef, useState } from "react";

// Permet d'envoyer une vidéo : par fichier ou par un court clip webcam.
export default function ChoixVideo({ onFichier, occupe, duree = 3, libelle = "Envoyer" }) {
  const [mode, setMode] = useState("fichier");
  const [fichier, setFichier] = useState(null);
  const [apercu, setApercu] = useState(null);

  useEffect(() => {
    if (!fichier) return setApercu(null);
    const u = URL.createObjectURL(fichier);
    setApercu(u);
    return () => URL.revokeObjectURL(u);
  }, [fichier]);

  return (
    <div className="bloc">
      <div className="onglets" role="tablist">
        <button role="tab" aria-selected={mode === "fichier"} className={mode === "fichier" ? "actif" : ""} onClick={() => setMode("fichier")}>Fichier</button>
        <button role="tab" aria-selected={mode === "webcam"} className={mode === "webcam" ? "actif" : ""} onClick={() => setMode("webcam")}>Webcam</button>
      </div>

      {mode === "fichier" ? (
        <label className="champ">
          <span>Vidéo courte (mp4, mov, webm, avi — 50 Mo max)</span>
          <input type="file" accept="video/*" onChange={(e) => setFichier(e.target.files[0] || null)} />
        </label>
      ) : (
        <Webcam duree={duree} onClip={setFichier} />
      )}

      {apercu && <video className="video" src={apercu} controls playsInline muted />}

      <button className="btn" disabled={!fichier || occupe} onClick={() => onFichier(fichier)}>
        {occupe ? "Analyse en cours…" : libelle}
      </button>
      <p className="petit muet">La vidéo est envoyée au serveur pour l'analyse, puis supprimée juste après. Seuls le mot proposé, la confiance et la date sont gardés.</p>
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
      {etat === "enregistre" && <p className="gros rouge" role="status">● Enregistrement… {reste}</p>}
      <p className="petit muet">Place tes mains bien visibles, avec une bonne lumière.</p>
    </div>
  );
}
