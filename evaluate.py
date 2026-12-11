"""evaluate.py : comparaison du Q-learning et des baselines sur épisodes de test (étape 6).

Utilisation :  python evaluate.py            (100 épisodes, 3 niveaux, 3 graines)
               python evaluate.py --episodes 20     (essai rapide)

Pour chaque méthode et chaque niveau de poussière (faible, moyen, fort, jamais vus à
l'entraînement), on joue ``n_test_episodes`` épisodes avec les MÊMES graines de bruit
pour tous. Les méthodes avec aléa (aléatoire, Q-learning) sont répétées sur les graines
de ``qlearning.seeds`` (une table Q par graine) ; on rapporte moyenne et écart-type
entre graines. Le glouton est déterministe : son écart-type vaut 0.

Sorties dans results/ :
  metrics.csv                  tableau complet (moyenne et écart-type par méthode/niveau)
  robustesse.csv               baisse de couverture entre poussière faible et forte
  histogramme_couverture.png   couverture moyenne par niveau de poussière
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from agents.baselines import GreedyAgent, RandomAgent, evaluate_agent
from agents.qlearning import QLearningAgent
from env.inspection_env import load_config

ROOT = Path(__file__).resolve().parent
METRICS = ["coverage", "collisions", "steps", "battery_left", "total_reward"]
LEVEL_LABELS = {"low": "faible", "medium": "moyenne", "high": "forte"}
LABELS = {"aleatoire": "Aléatoire", "glouton": "Glouton", "qlearning": "Q-learning",
          "glouton_oracle": "Glouton oracle"}


def build_agents(cfg: dict, models_dir: Path, seeds: list[int], include_oracle: bool = True) -> dict:
    """Renvoie {nom: [(graine, agent), ...]} ; une entrée par graine pour les agents aléatoires."""
    agents = {
        "aleatoire": [(s, RandomAgent(seed=s)) for s in seeds],
        "glouton": [(0, GreedyAgent())],
        "qlearning": [],
    }
    for s in seeds:
        path = models_dir / f"qtable_seed{s}.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} introuvable : lance d'abord python -m agents.train")
        agents["qlearning"].append((s, QLearningAgent.load(path, seed=s)))
    if include_oracle:
        agents["glouton_oracle"] = [(0, GreedyAgent(use_true_position=True))]
    return agents


def run_evaluation(cfg: dict, models_dir: Path, seeds: list[int] | None = None,
                   n_episodes: int | None = None, include_oracle: bool = True) -> pd.DataFrame:
    """Tableau (méthode, niveau) -> moyenne et écart-type entre graines de chaque métrique."""
    seeds = list(seeds if seeds is not None else cfg["qlearning"]["seeds"])
    agents = build_agents(cfg, models_dir, seeds, include_oracle)
    rows = []
    for name, runs in agents.items():
        for label, level in cfg["dust"]["test_levels"].items():
            per_seed = [evaluate_agent(agent, level, n_episodes=n_episodes, config=cfg)["mean"]
                        for _, agent in runs]
            row = {"methode": name, "niveau": label, "dust_level": level, "n_graines": len(runs)}
            for m in METRICS:
                vals = np.array([r[m] for r in per_seed])
                row[m] = float(vals.mean())
                row[m + "_std"] = float(vals.std())
            row["taux_succes"] = float(np.mean([r["success"] for r in per_seed]))
            rows.append(row)
    return pd.DataFrame(rows)


def robustness_table(df: pd.DataFrame) -> pd.DataFrame:
    """Baisse de couverture entre poussière faible et forte (plus petit = plus robuste)."""
    out = []
    for name, g in df.groupby("methode", sort=False):
        g = g.set_index("niveau")
        out.append({"methode": name, "couverture_faible": g.loc["low", "coverage"],
                    "couverture_forte": g.loc["high", "coverage"],
                    "baisse": g.loc["low", "coverage"] - g.loc["high", "coverage"]})
    return pd.DataFrame(out)


def plot_coverage(df: pd.DataFrame, path: Path) -> None:
    """Histogramme groupé : couverture moyenne par niveau de poussière, une barre par méthode."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    levels = list(dict.fromkeys(df["niveau"]))
    methods = list(dict.fromkeys(df["methode"]))
    width = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for i, name in enumerate(methods):
        g = df[df["methode"] == name].set_index("niveau").loc[levels]
        x = np.arange(len(levels)) + i * width
        ax.bar(x, g["coverage"] * 100, width, yerr=g["coverage_std"] * 100, capsize=3,
               label=LABELS.get(name, name), hatch="//" if name == "glouton_oracle" else None)
    ticks = [f"poussière {LEVEL_LABELS.get(lv, lv)}\n({df[df['niveau'] == lv]['dust_level'].iloc[0]})"
             for lv in levels]
    ax.set_xticks(np.arange(len(levels)) + width * (len(methods) - 1) / 2, ticks)
    ax.set_ylabel("couverture moyenne (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Couverture des points d'inspection par niveau de poussière")
    ax.grid(axis="y", alpha=0.3)
    # Légende sous le graphique : à l'intérieur, elle cachait la barre « aléatoire ».
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=len(methods), frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Évalue le Q-learning et les baselines (étape 6).")
    parser.add_argument("--episodes", type=int, default=None, help="par défaut : config.yaml (100)")
    parser.add_argument("--no-oracle", action="store_true", help="n'évalue pas le glouton oracle")
    args = parser.parse_args(argv)

    cfg = load_config()
    results_dir = ROOT / cfg["paths"]["results"]
    df = run_evaluation(cfg, ROOT / cfg["paths"]["models"], n_episodes=args.episodes,
                        include_oracle=not args.no_oracle)
    rob = robustness_table(df)

    results_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_dir / "metrics.csv", index=False, float_format="%.4f")
    rob.to_csv(results_dir / "robustesse.csv", index=False, float_format="%.4f")
    plot_coverage(df, results_dir / "histogramme_couverture.png")

    pd.set_option("display.width", 160)
    show = df[["methode", "niveau", "coverage", "coverage_std", "collisions", "steps",
               "battery_left", "total_reward"]].round(3)
    print(show.to_string(index=False))
    print("\nRobustesse (baisse de couverture faible -> forte) :")
    print(rob.round(3).to_string(index=False))
    print(f"\nFichiers écrits dans {results_dir}")


if __name__ == "__main__":
    main()