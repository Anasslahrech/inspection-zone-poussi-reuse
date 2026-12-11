"""qlearning.py : agent Q-learning tabulaire (étape 5).

Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]

- La table Q est un tableau NumPy (n_états x 5), initialisé à 0.
- Exploration epsilon-greedy ; epsilon décroît linéairement de ``epsilon_start`` à
  ``epsilon_end`` sur les ``decay_fraction`` premiers de l'entraînement.
- Les égalités de Q (états jamais visités) sont départagées au hasard, sinon l'agent
  répéterait toujours l'action 0 (haut) dans les états inconnus.
- Même interface que les baselines : ``agent.reset()`` puis ``agent.act(obs, env)``,
  donc ``run_episode`` et ``evaluate_agent`` fonctionnent tels quels.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


class QLearningAgent:
    name = "qlearning"

    def __init__(self, n_states: int, n_actions: int = 5, alpha: float = 0.1,
                 gamma: float = 0.99, epsilon_start: float = 1.0,
                 epsilon_end: float = 0.05, seed: int | None = None):
        self.n_states, self.n_actions = int(n_states), int(n_actions)
        self.alpha, self.gamma = float(alpha), float(gamma)
        self.epsilon_start, self.epsilon_end = float(epsilon_start), float(epsilon_end)
        self.epsilon = self.epsilon_start
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros((self.n_states, self.n_actions), dtype=np.float32)
        self.greedy = False  # True : pas d'exploration (évaluation)

    @classmethod
    def from_config(cls, cfg: dict, n_states: int, seed: int | None = None) -> "QLearningAgent":
        q = cfg["qlearning"]
        return cls(n_states, alpha=q["alpha"], gamma=q["gamma"],
                   epsilon_start=q["epsilon_start"], epsilon_end=q["epsilon_end"], seed=seed)

    def reset(self) -> None:
        pass

    # ------------------------------------------------------------- politique
    def best_action(self, obs: int) -> int:
        row = self.q[int(obs)]
        best = np.flatnonzero(row == row.max())
        return int(best[0]) if len(best) == 1 else int(self.rng.choice(best))

    def act(self, obs, env=None) -> int:
        if not self.greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.best_action(obs)

    # ---------------------------------------------------------- apprentissage
    def update(self, obs: int, action: int, reward: float, next_obs: int, terminated: bool) -> None:
        """Mise à jour de Q. Pas d'amorçage sur un état terminal (``terminated``) ;
        une troncature (limite de pas) amorce normalement."""
        target = reward if terminated else reward + self.gamma * float(self.q[int(next_obs)].max())
        self.q[int(obs), action] += self.alpha * (target - self.q[int(obs), action])

    def set_epsilon(self, episode: int, n_episodes: int, decay_fraction: float = 0.7) -> float:
        span = max(1.0, decay_fraction * n_episodes)
        frac = min(1.0, episode / span)
        self.epsilon = self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)
        return self.epsilon

    # ----------------------------------------------------------- sauvegarde
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, q=self.q, alpha=self.alpha, gamma=self.gamma)

    @classmethod
    def load(cls, path: str | Path, seed: int | None = None) -> "QLearningAgent":
        data = np.load(Path(path))
        q = data["q"]
        agent = cls(q.shape[0], q.shape[1], alpha=float(data["alpha"]),
                    gamma=float(data["gamma"]), seed=seed)
        agent.q = q.astype(np.float32)
        agent.greedy = True
        agent.epsilon = 0.0
        return agent