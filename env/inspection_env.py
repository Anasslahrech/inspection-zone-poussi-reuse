"""InspectionEnv : environnement Gymnasium d'inspection sur grille 2D.

Étape 3 du projet : la poussière est branchée (voir env/dust.py). La carte
(obstacles, points d'inspection, zones de poussière) est générée à partir d'une
graine ; dans une zone poussiéreuse, la position perçue peut être décalée d'une
case et une inspection peut échouer.

Conventions
-----------
- Les positions sont des tuples (ligne, colonne), origine en haut à gauche.
- Actions : 0 = haut (ligne - 1), 1 = bas, 2 = gauche, 3 = droite, 4 = inspecter.
- Observation : entier unique encodant (position PERÇUE, points déjà inspectés,
  palier de batterie). Seule la position est brouillée ; les points inspectés et
  la batterie sont ceux de l'état réel.
- dust_level : float entre 0 et 1, ou la chaîne "train" pour tirer un niveau dans
  dust.train_range à chaque reset.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces

from env.dust import inspection_succeeds, perceive_position, sample_dust_level

UP, DOWN, LEFT, RIGHT, INSPECT = range(5)
MOVES = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}
ACTION_NAMES = ["haut", "bas", "gauche", "droite", "inspecter"]


def load_config(path: str | Path | None = None) -> dict:
    """Charge config.yaml (par défaut celui à la racine du projet)."""
    if path is None:
        path = Path(__file__).resolve().parent.parent / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def reachable_cells(obstacles: np.ndarray, start: tuple[int, int]) -> list[tuple[int, int]]:
    """Cases libres atteignables depuis ``start`` (parcours en largeur), triées."""
    size_r, size_c = obstacles.shape
    seen = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in MOVES.values():
            nr, nc = r + dr, c + dc
            if 0 <= nr < size_r and 0 <= nc < size_c and not obstacles[nr, nc] and (nr, nc) not in seen:
                seen.add((nr, nc))
                queue.append((nr, nc))
    return sorted(seen)


def generate_map(env_cfg: dict, seed: int) -> dict:
    """Génère une carte reproductible à partir d'une graine (exigence F1).

    Les points d'inspection et les zones de poussière sont placés uniquement sur
    des cases atteignables depuis la case de départ, jamais sur la case de départ
    pour les points.
    """
    size = int(env_cfg["grid_size"])
    n_cells = size * size
    start = tuple(env_cfg.get("start_pos", [0, 0]))
    start_idx = start[0] * size + start[1]
    rng = np.random.default_rng(seed)

    n_pts_lo, n_pts_hi = env_cfg["n_points"]
    for _ in range(200):  # on retire la carte si trop peu de cases atteignables
        obstacle_ratio = rng.uniform(*env_cfg["obstacle_ratio"])
        n_obstacles = int(round(obstacle_ratio * n_cells))
        candidates = np.array([i for i in range(n_cells) if i != start_idx])
        obstacle_idx = rng.choice(candidates, size=n_obstacles, replace=False)
        obstacles = np.zeros((size, size), dtype=bool)
        obstacles.flat[obstacle_idx] = True

        n_points = int(rng.integers(n_pts_lo, n_pts_hi + 1))
        pool = [cell for cell in reachable_cells(obstacles, start) if cell != start]
        if len(pool) >= n_points:
            break
    else:
        raise RuntimeError("Impossible de générer une carte valide avec cette configuration.")

    point_idx = rng.choice(len(pool), size=n_points, replace=False)
    points = [pool[i] for i in point_idx]

    dust_ratio = rng.uniform(*env_cfg["dust_ratio"])
    n_dust = min(int(round(dust_ratio * n_cells)), len(pool))
    dust_idx = rng.choice(len(pool), size=n_dust, replace=False)
    dust = np.zeros((size, size), dtype=bool)
    for i in dust_idx:
        dust[pool[i]] = True

    return {"obstacles": obstacles, "points": points, "dust": dust, "start": start}


class InspectionEnv(gym.Env):
    """Robot/drone qui doit inspecter tous les points d'une grille (carrière, chantier...)."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, config: dict | None = None, map_seed: int | None = None,
                 dust_level: float | str = 0.0, render_mode: str | None = None):
        super().__init__()
        self.cfg = config if config is not None else load_config()
        e = self.cfg["env"]
        self.rewards = self.cfg["rewards"]
        self.render_mode = render_mode

        self.size = int(e["grid_size"])
        self.battery_max = int(e["battery_max"])
        self.battery_step = int(e["battery_levels_step"])
        self.max_steps = int(e["max_steps"])
        self.move_cost = int(e["move_cost"])
        self.inspect_cost = int(e["inspect_cost"])
        self.terminate_on_collision = bool(e.get("terminate_on_collision", False))
        self.default_map_seed = int(e["map_seed"]) if map_seed is None else int(map_seed)

        # Poussière : niveau fixe, ou "train" = tirage dans dust.train_range à chaque reset.
        d = self.cfg.get("dust", {})
        self.train_range = d.get("train_range", [0.1, 0.6])
        self.shift_factor = float(d.get("position_shift_prob_factor", 1.0))
        self.fail_factor = float(d.get("inspect_fail_factor", 1.0))
        self._dust_is_train = False
        self.dust_level = 0.0
        self._set_dust_level(dust_level)

        # Espace d'états : position x masque des points (2^max_points) x paliers de batterie.
        self.max_points = int(e["n_points"][1])
        self.n_battery_levels = -(-self.battery_max // self.battery_step)  # plafond
        self.n_states = self.size * self.size * (2 ** self.max_points) * self.n_battery_levels
        self.observation_space = spaces.Discrete(self.n_states)
        self.action_space = spaces.Discrete(5)

        self._needs_reset = True
        self._load_map(self.default_map_seed)

    def _set_dust_level(self, value: float | str) -> None:
        if isinstance(value, str):
            if value != "train":
                raise ValueError(f"dust_level doit être un nombre ou 'train', pas {value!r}")
            self._dust_is_train = True
        else:
            level = float(value)
            if not 0.0 <= level <= 1.0:
                raise ValueError(f"dust_level doit être entre 0 et 1, pas {level}")
            self._dust_is_train = False
            self.dust_level = level

    # ------------------------------------------------------------------ carte
    def _load_map(self, map_seed: int) -> None:
        self.map_seed = int(map_seed)
        m = generate_map(self.cfg["env"], self.map_seed)
        self.obstacles = m["obstacles"]
        self.points = m["points"]
        self.dust = m["dust"]
        self.start = m["start"]
        self.n_points = len(self.points)
        self._point_index = {cell: i for i, cell in enumerate(self.points)}

    # ------------------------------------------------------------ observation
    def _perceived_position(self) -> tuple[int, int]:
        """Position vue par l'agent : brouillée dans les zones poussiéreuses (dust.py)."""
        return perceive_position(self.pos, self.dust, self.dust_level,
                                 self.np_random, self.shift_factor)

    def _battery_level(self) -> int:
        """Palier de batterie : batterie 1..20 -> 0, 21..40 -> 1, ..., 81..100 -> 4."""
        level = (self.battery - 1) // self.battery_step
        return int(min(max(level, 0), self.n_battery_levels - 1))

    def _encode(self, pos: tuple[int, int]) -> int:
        mask = 0
        for i, done in enumerate(self.inspected):
            if done:
                mask |= 1 << i
        pos_idx = pos[0] * self.size + pos[1]
        return int((pos_idx * (2 ** self.max_points) + mask) * self.n_battery_levels
                   + self._battery_level())

    def _observe(self) -> int:
        perceived = self._perceived_position()
        self.perceived_path.append(perceived)  # pour le rendu du trajet perçu
        return self._encode(perceived)

    def _info(self) -> dict:
        return {
            "position": self.pos,
            "battery": self.battery,
            "steps": self.steps,
            "collisions": self.collisions,
            "n_inspected": int(self.inspected.sum()),
            "n_points": self.n_points,
            "coverage": float(self.inspected.sum()) / self.n_points,
            "dust_level": self.dust_level,
            "failed_inspections": self.failed_inspections,
            "last_inspect_failed": self.last_inspect_failed,
        }

    # ------------------------------------------------------------- Gymnasium
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)  # initialise self.np_random (bruit de poussière)
        options = options or {}
        if "map_seed" in options and int(options["map_seed"]) != self.map_seed:
            self._load_map(options["map_seed"])
        if "dust_level" in options:
            self._set_dust_level(options["dust_level"])
        if self._dust_is_train:
            self.dust_level = sample_dust_level(self.train_range, self.np_random)

        self.pos = self.start
        self.battery = self.battery_max
        self.steps = 0
        self.collisions = 0
        self.failed_inspections = 0
        self.last_inspect_failed = False
        self.inspected = np.zeros(self.n_points, dtype=bool)
        self.path = [self.pos]            # trajet réel
        self.perceived_path = []          # trajet perçu (rempli par _observe)
        self._needs_reset = False
        return self._observe(), self._info()

    def step(self, action: int):
        if self._needs_reset:
            raise RuntimeError("Appelle reset() avant step() (épisode terminé ou jamais démarré).")
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"Action invalide : {action}")

        r = self.rewards
        reward = r["step"]
        self.steps += 1
        self.last_inspect_failed = False
        terminated = truncated = False
        was_in_dust = bool(self.dust[self.pos])

        if action == INSPECT:
            self.battery -= self.inspect_cost
            idx = self._point_index.get(self.pos)
            if idx is not None and not self.inspected[idx]:
                if inspection_succeeds(self.pos, self.dust, self.dust_level,
                                       self.np_random, self.fail_factor):
                    self.inspected[idx] = True
                    reward += r["point_inspected"]
                else:
                    # Inspection ratée à cause de la poussière : la batterie est dépensée,
                    # le point reste à inspecter. Pas de pénalité "case vide" (le point
                    # est bien là) ; récompense optionnelle rewards.failed_inspect (0 par défaut).
                    self.failed_inspections += 1
                    self.last_inspect_failed = True
                    reward += r.get("failed_inspect", 0.0)
            else:
                reward += r["empty_inspect"]
        else:
            self.battery -= self.move_cost
            dr, dc = MOVES[action]
            nr, nc = self.pos[0] + dr, self.pos[1] + dc
            if not (0 <= nr < self.size and 0 <= nc < self.size) or self.obstacles[nr, nc]:
                # Mur ou obstacle : l'agent reste sur place.
                self.collisions += 1
                reward += r["collision"]
                if self.terminate_on_collision:
                    terminated = True
            else:
                self.pos = (nr, nc)
                if self.dust[self.pos] and not was_in_dust:
                    reward += r["enter_dust"]  # entrée dans une zone de poussière
        self.path.append(self.pos)

        if self.inspected.all():
            reward += r["all_inspected"]
            terminated = True
        elif self.battery <= 0:
            reward += r["battery_empty"]
            terminated = True
        if not terminated and self.steps >= self.max_steps:
            truncated = True

        if terminated or truncated:
            self._needs_reset = True
        return self._observe(), float(reward), terminated, truncated, self._info()

    # ----------------------------------------------------------------- rendu
    def render(self) -> str | None:
        """Rendu texte : # obstacle, , poussière, P point à inspecter, x point inspecté, A agent."""
        if self.render_mode != "ansi":
            return None
        rows = []
        for r in range(self.size):
            row = []
            for c in range(self.size):
                cell = (r, c)
                if cell == self.pos:
                    ch = "A"
                elif self.obstacles[r, c]:
                    ch = "#"
                elif cell in self._point_index:
                    ch = "x" if self.inspected[self._point_index[cell]] else "P"
                elif self.dust[r, c]:
                    ch = ","
                else:
                    ch = "."
                row.append(ch)
            rows.append("".join(row))
        return "\n".join(rows)