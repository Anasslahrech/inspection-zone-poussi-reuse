"""render.py : rendu matplotlib de la carte et du trajet de l'agent (exigence F6).

Usage dans le code :

    from env.render import plot_episode
    fig, ax = plot_episode(env, title="Agent aléatoire")
    fig.savefig("results/trajet.png", dpi=150)

``plot_episode`` lit ``env.path`` (trajet réel) et ``env.perceived_path`` (trajet
perçu, brouillé par la poussière), remplis par InspectionEnv pendant l'épisode.

Exemple prêt à lancer (agent aléatoire, depuis la racine du projet) :

    python -m env.render
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

# 0 = case libre, 1 = zone poussiéreuse, 2 = obstacle
_CMAP = ListedColormap(["#f7f7f7", "#e3cfa8", "#444444"])


def _base_grid(env) -> np.ndarray:
    grid = np.zeros((env.size, env.size), dtype=int)
    grid[env.dust] = 1
    grid[env.obstacles] = 2
    return grid


def plot_map(env, ax=None):
    """Dessine la carte : cases libres, poussière, obstacles, points, départ."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(_base_grid(env), cmap=_CMAP, vmin=0, vmax=2)

    # Grille
    ax.set_xticks(np.arange(-0.5, env.size, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, env.size, 1), minor=True)
    ax.grid(which="minor", color="#cccccc", linewidth=0.6)
    ax.tick_params(which="both", length=0)
    ax.set_xticks(range(env.size))
    ax.set_yticks(range(env.size))

    # Points d'inspection : orange si non inspecté, vert si inspecté
    inspected = getattr(env, "inspected", np.zeros(env.n_points, dtype=bool))
    for i, (r, c) in enumerate(env.points):
        done = bool(inspected[i])
        ax.scatter(c, r, marker="*", s=260, color="#2e9e4f" if done else "#f28e2b",
                   edgecolors="black", linewidths=0.8, zorder=3)

    # Départ
    ax.scatter(env.start[1], env.start[0], marker="s", s=140, facecolors="none",
               edgecolors="#1f77b4", linewidths=2, zorder=3)
    return ax


def plot_trajectory(env, ax, show_perceived: bool = True) -> None:
    """Ajoute le trajet réel (bleu) et, si demandé, le trajet perçu (rouge pointillé)."""
    path = getattr(env, "path", [])
    if len(path) >= 2:
        rows = [p[0] for p in path]
        cols = [p[1] for p in path]
        ax.plot(cols, rows, "-", color="#1f77b4", linewidth=1.8, alpha=0.85, zorder=2)
        ax.annotate("", xy=(cols[-1], rows[-1]), xytext=(cols[-2], rows[-2]),
                    arrowprops={"arrowstyle": "->", "color": "#1f77b4", "lw": 2}, zorder=4)
    if len(path) >= 1:
        ax.scatter(path[-1][1], path[-1][0], marker="o", s=110, color="#1f77b4",
                   edgecolors="white", linewidths=1.2, zorder=5)

    perceived = getattr(env, "perceived_path", [])
    if show_perceived and len(perceived) >= 2:
        # Décalage léger pour distinguer le trajet perçu du trajet réel.
        rows = [p[0] + 0.12 for p in perceived]
        cols = [p[1] + 0.12 for p in perceived]
        ax.plot(cols, rows, ":", color="#d62728", linewidth=1.4, alpha=0.9, zorder=2)


def plot_episode(env, title: str | None = None, show_perceived: bool = True):
    """Figure complète : carte + trajet + légende. Retourne (fig, ax)."""
    fig, ax = plt.subplots(figsize=(7, 7))
    plot_map(env, ax)
    plot_trajectory(env, ax, show_perceived=show_perceived)

    n_done = int(env.inspected.sum()) if hasattr(env, "inspected") else 0
    base_title = title or "Trajet de l'agent"
    ax.set_title(f"{base_title}\n{n_done}/{env.n_points} points inspectés · "
                 f"poussière = {env.dust_level:.2f} · {env.steps} pas · "
                 f"{env.collisions} collisions", fontsize=10)

    handles = [
        Line2D([0], [0], color="#1f77b4", lw=2, label="trajet réel"),
        Line2D([0], [0], color="#d62728", lw=1.4, ls=":", label="trajet perçu"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#f28e2b",
               markeredgecolor="black", markersize=14, label="point à inspecter"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#2e9e4f",
               markeredgecolor="black", markersize=14, label="point inspecté"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#e3cfa8",
               markeredgecolor="#999999", markersize=11, label="zone poussiéreuse"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#444444",
               markersize=11, label="obstacle"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False,
              fontsize=9)
    fig.tight_layout()
    return fig, ax


def _demo(dust_level: float = 0.6, seed: int = 0, out: str = "results/trajet_exemple.png") -> None:
    """Joue un épisode avec un agent aléatoire et sauvegarde l'image du trajet."""
    from env.inspection_env import InspectionEnv  # import local : évite un cycle à l'import

    env = InspectionEnv(dust_level=dust_level)
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    done = False
    while not done:
        _, _, terminated, truncated, _ = env.step(int(rng.integers(env.action_space.n)))
        done = terminated or truncated

    fig, _ = plot_episode(env, title="Agent aléatoire (exemple)")
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Image enregistrée : {out_path}")
    plt.show()


if __name__ == "__main__":
    _demo()