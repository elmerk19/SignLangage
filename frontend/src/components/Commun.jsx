import { useEffect, useState } from "react";
import { BASE, videoPrivee } from "../api.js";

export function Chargement({ texte = "Chargement…" }) {
  return <p className="muet" role="status">{texte}</p>;
}

export function Erreur({ erreur }) {
  if (!erreur) return null;
  return <p className="alerte alerte-rouge" role="alert">{erreur.message || String(erreur)}</p>;
}

// Vidéo de référence (publique)
export function Video({ chemin, ...autres }) {
  return <video className="video" src={BASE + chemin} controls loop muted playsInline preload="metadata" {...autres} />;
}

// Vidéo qui demande le jeton (contribution)
export function VideoPrivee({ chemin }) {
  const [url, setUrl] = useState(null);
  const [erreur, setErreur] = useState(null);
  useEffect(() => {
    let actif = true;
    let locale = null;
    videoPrivee(chemin)
      .then((u) => {
        locale = u;
        if (actif) setUrl(u);
      })
      .catch((e) => actif && setErreur(e));
    return () => {
      actif = false;
      if (locale) URL.revokeObjectURL(locale);
    };
  }, [chemin]);
  if (erreur) return <Erreur erreur={erreur} />;
  if (!url) return <Chargement />;
  return <video className="video" src={url} controls playsInline />;
}

export function Statut({ statut }) {
  const t = {
    reconnu: ["Reconnu", "vert"],
    incertain: ["Incertain", "orange"],
    video_inexploitable: ["Vidéo inexploitable", "rouge"],
    valide: ["Validé", "vert"],
    a_valider: ["À valider", "orange"],
    en_attente: ["En attente", "orange"],
    validee: ["Validée", "vert"],
    rejetee: ["Rejetée", "rouge"],
  }[statut] || [statut, "gris"];
  return <span className={"pastille " + t[1]}>{t[0]}</span>;
}

export function Pourcent({ valeur }) {
  return <span className="num">{Math.round(valeur * 100)} %</span>;
}

export function Mot({ s }) {
  // un mot avec ses traductions
  return (
    <span>
      <strong>{s.mot_en || s.mot}</strong>
      {(s.fr || s.mot_fr) && <> · {s.fr || s.mot_fr}</>}
      {(s.ar || s.mot_ar) && <span className="ar" lang="ar" dir="rtl"> {s.ar || s.mot_ar}</span>}
    </span>
  );
}
