import { useEffect, useState, useCallback } from "react";

// Charge des données au montage et permet de recharger.
export function useCharge(fonction, deps = []) {
  const [donnees, setDonnees] = useState(null);
  const [erreur, setErreur] = useState(null);
  const [chargement, setChargement] = useState(true);
  const charger = useCallback(() => {
    setChargement(true);
    setErreur(null);
    return fonction()
      .then(setDonnees)
      .catch(setErreur)
      .finally(() => setChargement(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  useEffect(() => {
    charger();
  }, [charger]);
  return { donnees, erreur, chargement, recharger: charger, setDonnees };
}
