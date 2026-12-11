"""baselines.py : agents sans apprentissage et boucle d'évaluation (étape 4).

Deux baselines du cahier des charges :

- ``RandomAgent``  : choisit une action uniformément parmi les 5 (couverture faible).
- ``GreedyAgent``  : va vers le point non inspecté le plus proche (plus court chemin,
  parcours en largeur) et l'inspecte. Il connaît la carte et les points déjà inspectés,
  mais se repère avec la position PERÇUE (celle de l'observation, brouillée par la
  poussière) : il ignore la poussière et la batterie, comme le précise le cahier des
  charges. Quand la position est faussée, il part dans la mauvaise direction, percute
  des obstacles ou inspecte une case vide.
- ``GreedyAgent(use_true_position=True)`` : variante « oracle » qui lit la vraie
  position. Elle ne se perd jamais et sert de plafond théorique, pas de baseline.

Tous les agents ont la même interface : ``agent.reset()`` puis ``agent.act(obs, env)``.
``run_episode`` et ``evaluate_agent`` mesurent les métriques du cahier des charges
(couverture, collisions, pas, batterie restante, récompense cumulée).
"""
from __future__ import annotations

from collections import deque

import numpy as np

from env.inspection_env import INSPECT, MOVES, InspectionEnv, load_config


class RandomAgent:
    """Baseline aléatoire : action uniforme parmi les 5 actions."""

    name = "aleatoire"

    def __init__(self, n_actions: int = 5, seed: int | None = None):
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def act(self, obs, env=None) -> int:
        return int(self.rng.integers(self.n_actions))


class GreedyAgent:
    """Baseline gloutonne : point non inspecté le plus proche, par plus court chemin."""

    def __init__(self, use_true_position: bool = False):
        self.use_true_position = use_true_position
        self.name = "glouton_oracle" if use_true_position else "glouton"

    def reset(self) -> None:
        pass

    @staticmethod
    def decode_position(obs: int, env: InspectionEnv) -> tuple[int, int]:
        """Position (ligne, colonne) contenue dans l'observation entière."""
        pos_idx = int(obs) // ((2 ** env.max_points) * env.n_battery_levels)
        return divmod(pos_idx, env.size)

    def act(self, obs, env: InspectionEnv) -> int:
        pos = env.pos if self.use_true_position else self.decode_position(obs, env)
        todo = {p for i, p in enumerate(env.points) if not env.inspected[i]}
        if pos in todo:
            return INSPECT
        return self._first_move(env, pos, todo)

    @staticmethod
    def _first_move(env: InspectionEnv, start: tuple[int, int], targets: set) -> int:
        """Premier déplacement du plus court chemin vers la cible la plus proche."""
        first = {start: None}  # case -> premier déplacement utilisé pour l'atteindre
        queue = deque([start])
        while queue:
            cell = queue.popleft()
            if cell in targets:
                return first[cell]
            for action, (dr, dc) in MOVES.items():
                nxt = (cell[0] + dr, cell[1] + dc)
                if (0 <= nxt[0] < env.size and 0 <= nxt[1] < env.size
                        and not env.obstacles[nxt] and nxt not in first):
                    first[nxt] = action if cell == start else first[cell]
                    queue.append(nxt)
        return INSPECT  # aucune cible atteignable (ne devrait pas arriver)


def run_episode(env: InspectionEnv, agent, seed: int | None = None,
                options: dict | None = None) -> dict:
    """Joue un épisode complet et renvoie ses métriques."""
    obs, info = env.reset(seed=seed, options=options)
    agent.reset()
    total_reward, terminated, truncated = 0.0, False, False
    while not (terminated or truncated):
        obs, reward, terminated, truncated, info = env.step(agent.act(obs, env))
        total_reward += reward
    return {
        "coverage": info["coverage"],
        "collisions": info["collisions"],
        "steps": info["steps"],
        "battery_left": max(info["battery"], 0),
        "total_reward": total_reward,
        "failed_inspections": info["failed_inspections"],
        "success": bool(info["n_inspected"] == info["n_points"]),
    }


def evaluate_agent(agent, dust_level: float, n_episodes: int | None = None,
                   config: dict | None = None, map_seed: int | None = None,
                   seed_offset: int | None = None) -> dict:
    """Évalue un agent sur ``n_episodes`` épisodes à un niveau de poussière fixe.

    Les graines de bruit valent ``seed_offset + i`` (config : evaluation.
    test_noise_seed_offset), donc jamais vues à l'entraînement et identiques pour
    tous les agents : la comparaison est équitable.

    Renvoie ``{"mean": {métrique: moyenne}, "std": {...}, "episodes": [dict, ...]}``.
    """
    cfg = config if config is not None else load_config()
    n_episodes = n_episodes or int(cfg["evaluation"]["n_test_episodes"])
    if seed_offset is None:
        seed_offset = int(cfg["evaluation"]["test_noise_seed_offset"])
    env = InspectionEnv(config=cfg, map_seed=map_seed, dust_level=dust_level)
    episodes = [run_episode(env, agent, seed=seed_offset + i,
                            options={"dust_level": dust_level}) for i in range(n_episodes)]
    keys = list(episodes[0])
    arr = {k: np.array([ep[k] for ep in episodes], dtype=float) for k in keys}
    return {"mean": {k: float(v.mean()) for k, v in arr.items()},
            "std": {k: float(v.std()) for k, v in arr.items()},
            "episodes": episodes}


if __name__ == "__main__":
    # Résumé rapide : python -m agents.baselines
    cfg = load_config()
    levels = cfg["dust"]["test_levels"]
    print(f"{'agent':<15}{'poussière':>10}{'couverture':>12}{'collisions':>12}{'pas':>8}{'batterie':>10}")
    for agent in (RandomAgent(seed=0), GreedyAgent(), GreedyAgent(use_true_position=True)):
        for label, level in levels.items():
            m = evaluate_agent(agent, level, config=cfg)["mean"]
            print(f"{agent.name:<15}{label + ' ' + str(level):>10}{m['coverage']:>12.3f}"
                  f"{m['collisions']:>12.2f}{m['steps']:>8.1f}{m['battery_left']:>10.1f}")