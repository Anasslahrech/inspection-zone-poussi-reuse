"""train.py : boucle d'entraînement du Q-learning (étape 5).

Utilisation :  python -m agents.train            (3 graines, 20 000 épisodes)
               python -m agents.train --episodes 2000 --seeds 0   (essai rapide)

Pour chaque graine : une table Q est entraînée sur la carte fixe (map_seed), avec un
``dust_level`` tiré à chaque épisode dans ``dust.train_range`` (jamais les niveaux de
test). Sont sauvegardés : ``models/qtable_seed{k}.npz`` et
``results/train_rewards_seed{k}.csv`` ; puis la courbe ``results/courbe_recompense.png``.
"""
from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import numpy as np

from agents.qlearning import QLearningAgent
from env.inspection_env import MOVES, InspectionEnv, load_config

ROOT = Path(__file__).resolve().parent.parent


def distance_maps(env: InspectionEnv) -> list[np.ndarray]:
    """Pour chaque point d'inspection : distance (plus court chemin) depuis chaque case.

    Sert uniquement à calculer la récompense de rapprochement à l'entraînement ;
    l'agent n'y a pas accès (il ne voit que l'observation entière)."""
    maps = []
    for target in env.points:
        dist = np.full((env.size, env.size), np.inf)
        dist[target] = 0
        queue = deque([target])
        while queue:
            r, c = queue.popleft()
            for dr, dc in MOVES.values():
                n = (r + dr, c + dc)
                if (0 <= n[0] < env.size and 0 <= n[1] < env.size
                        and not env.obstacles[n] and dist[n] == np.inf):
                    dist[n] = dist[r, c] + 1
                    queue.append(n)
        maps.append(dist)
    return maps


def potential(env: InspectionEnv, maps: list[np.ndarray]) -> float:
    """Phi(s) = - distance jusqu'au point non inspecté le plus proche (0 si tout est fini)."""
    todo = [maps[i][env.pos] for i in range(env.n_points) if not env.inspected[i]]
    return -float(min(todo)) if todo else 0.0


def train_one_seed(cfg: dict, seed: int, n_episodes: int | None = None,
                   decay_fraction: float | None = None, progress: bool = True,
                   shaping: float | None = None):
    """Entraîne un agent. Renvoie (agent, tableau des métriques par épisode)."""
    q = cfg["qlearning"]
    n_episodes = int(n_episodes or q["n_episodes"])
    decay_fraction = float(decay_fraction if decay_fraction is not None
                           else q.get("epsilon_decay_fraction", 0.7))
    lo, hi = cfg["dust"]["train_range"]
    shaping = float(shaping if shaping is not None else q.get("shaping", 0.0))

    env = InspectionEnv(config=cfg)
    maps = distance_maps(env) if shaping else None
    agent = QLearningAgent.from_config(cfg, env.n_states, seed=seed)
    rng = np.random.default_rng(seed)  # tire le dust_level de chaque épisode
    # colonnes : récompense, couverture, collisions, pas, dust_level, epsilon
    log = np.zeros((n_episodes, 6), dtype=np.float64)

    iterator = range(n_episodes)
    if progress:
        try:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc=f"graine {seed}", unit="ep")
        except ImportError:
            pass

    for ep in iterator:
        eps = agent.set_epsilon(ep, n_episodes, decay_fraction)
        dust_level = float(rng.uniform(lo, hi))
        # La graine du bruit n'est fixée qu'au 1er épisode ; ensuite le générateur continue.
        obs, info = env.reset(seed=seed if ep == 0 else None, options={"dust_level": dust_level})
        total, terminated, truncated = 0.0, False, False
        phi = potential(env, maps) if shaping else 0.0
        while not (terminated or truncated):
            action = agent.act(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            total += reward  # on journalise la récompense de l'environnement, sans bonus
            if shaping:
                # Récompense de rapprochement (shaping par potentiel : gamma*Phi(s') - Phi(s)),
                # qui ne change pas la politique optimale.
                new_phi = 0.0 if terminated else potential(env, maps)
                reward += shaping * (cfg["qlearning"]["gamma"] * new_phi - phi)
                phi = new_phi
            agent.update(obs, action, reward, next_obs, terminated)
            obs = next_obs
        log[ep] = (total, info["coverage"], info["collisions"], info["steps"], dust_level, eps)
    return agent, log


def save_curve(logs: dict[int, np.ndarray], path: Path, window: int = 200) -> None:
    """Courbe de récompense par épisode (moyenne glissante), une ligne par graine."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for seed, log in logs.items():
        r = log[:, 0]
        w = min(window, len(r))
        smooth = np.convolve(r, np.ones(w) / w, mode="valid")
        ax.plot(np.arange(w - 1, len(r)), smooth, label=f"graine {seed}")
    ax.set_xlabel("épisode d'entraînement")
    ax.set_ylabel(f"récompense cumulée (moyenne sur {window} épisodes)")
    ax.set_title("Q-learning : courbe d'apprentissage")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Entraîne le Q-learning (étape 5).")
    parser.add_argument("--episodes", type=int, default=None, help="par défaut : config.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="par défaut : config.yaml")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config()
    seeds = args.seeds if args.seeds is not None else cfg["qlearning"]["seeds"]
    models_dir = ROOT / cfg["paths"]["models"]
    results_dir = ROOT / cfg["paths"]["results"]
    results_dir.mkdir(parents=True, exist_ok=True)

    logs = {}
    for seed in seeds:
        agent, log = train_one_seed(cfg, int(seed), n_episodes=args.episodes,
                                    progress=not args.no_progress)
        agent.save(models_dir / f"qtable_seed{seed}.npz")
        np.savetxt(results_dir / f"train_rewards_seed{seed}.csv", log, delimiter=",", fmt="%.4f",
                   header="reward,coverage,collisions,steps,dust_level,epsilon", comments="")
        logs[int(seed)] = log
        last = log[-500:]
        print(f"graine {seed} : 500 derniers épisodes -> récompense {last[:, 0].mean():.1f}, "
              f"couverture {last[:, 1].mean():.3f}, collisions {last[:, 2].mean():.2f}, "
              f"pas {last[:, 3].mean():.1f}")
    save_curve(logs, results_dir / "courbe_recompense.png")
    print(f"Modèles dans {models_dir}, courbe dans {results_dir / 'courbe_recompense.png'}")


if __name__ == "__main__":
    main()