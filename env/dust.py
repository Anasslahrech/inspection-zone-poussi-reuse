"""dust.py : modèle de poussière (étape 3).

La poussière rend l'observation partielle. Elle est pilotée par ``dust_level``
entre 0 (air clair) et 1 (visibilité très faible), et n'agit que dans les cases
marquées poussiéreuses (``dust_mask``) :

- position brouillée : la position perçue est décalée d'une case avec une
  probabilité ``shift_factor * dust_level`` ;
- inspection ratée : une inspection réussit avec la probabilité
  ``1 - fail_factor * dust_level``.

Toutes les fonctions reçoivent un générateur ``rng`` (numpy.random.Generator),
ce qui rend le bruit reproductible : l'environnement passe son ``np_random``,
initialisé par ``reset(seed=...)``.
"""
from __future__ import annotations

import numpy as np

_DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def dust_probability(dust_level: float, factor: float = 1.0) -> float:
    """Probabilité ``factor * dust_level`` ramenée dans [0, 1]."""
    return float(min(max(factor * dust_level, 0.0), 1.0))


def perceive_position(pos: tuple[int, int], dust_mask: np.ndarray, dust_level: float,
                      rng: np.random.Generator, shift_factor: float = 1.0) -> tuple[int, int]:
    """Position perçue par l'agent.

    Hors zone poussiéreuse, c'est la vraie position. Dans une zone poussiéreuse,
    avec la probabilité ``shift_factor * dust_level``, la position perçue est
    décalée d'une case, dans une direction tirée au hasard parmi celles qui
    restent dans la grille.
    """
    if not dust_mask[pos]:
        return pos
    p = dust_probability(dust_level, shift_factor)
    if p <= 0.0 or rng.random() >= p:
        return pos
    size_r, size_c = dust_mask.shape
    neighbours = [(pos[0] + dr, pos[1] + dc) for dr, dc in _DIRECTIONS
                  if 0 <= pos[0] + dr < size_r and 0 <= pos[1] + dc < size_c]
    return neighbours[int(rng.integers(len(neighbours)))]


def inspection_succeeds(pos: tuple[int, int], dust_mask: np.ndarray, dust_level: float,
                        rng: np.random.Generator, fail_factor: float = 1.0) -> bool:
    """Une inspection réussit-elle ? Toujours hors poussière ; sinon avec la
    probabilité ``1 - fail_factor * dust_level``."""
    if not dust_mask[pos]:
        return True
    p_fail = dust_probability(dust_level, fail_factor)
    if p_fail <= 0.0:
        return True
    return bool(rng.random() >= p_fail)


def sample_dust_level(train_range: tuple[float, float] | list[float],
                      rng: np.random.Generator) -> float:
    """Tire un ``dust_level`` dans la plage d'entraînement (uniforme)."""
    lo, hi = train_range
    return float(rng.uniform(lo, hi))