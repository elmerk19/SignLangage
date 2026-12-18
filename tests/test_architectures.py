"""Les trois réseaux ont la même entrée/sortie et se construisent par le même point d'entrée."""
import numpy as np
import torch

from entrainer_gru import Normaliseur, construire_modele, predire


def test_trois_architectures_meme_sortie():
    x = np.random.default_rng(0).normal(size=(6, 32, 149)).astype(np.float32)
    norm = Normaliseur(x)
    for arch in ("gru", "cnn1d", "transformer", "cnn_gru"):
        m = construire_modele(arch, 149, 16, 5, 1, 0.3, False)
        assert predire(m, x, norm).shape == (6, 5), arch


def test_rechargement_cnn1d():
    m = construire_modele("cnn1d", 149, 16, 4)
    m2 = construire_modele("cnn1d", 149, 16, 4)
    m2.load_state_dict(m.state_dict())
    m.eval(); m2.eval()
    x = torch.randn(2, 32, 149)
    assert torch.allclose(m(x), m2(x))
