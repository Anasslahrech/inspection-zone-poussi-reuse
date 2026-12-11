"""Tests de l'étape 6 : script d'évaluation."""
import tempfile
from pathlib import Path

import numpy as np
import pytest

from agents.qlearning import QLearningAgent
from env.inspection_env import InspectionEnv, load_config
from evaluate import METRICS, plot_coverage, robustness_table, run_evaluation


def _models_dir(tmp: str, seeds=(0, 1)) -> Path:
    n = InspectionEnv().n_states
    for s in seeds:
        QLearningAgent(n, seed=s).save(Path(tmp) / f"qtable_seed{s}.npz")
    return Path(tmp)


def test_run_evaluation_has_one_row_per_method_and_level():
    cfg = load_config()
    with tempfile.TemporaryDirectory() as tmp:
        df = run_evaluation(cfg, _models_dir(tmp), seeds=[0, 1], n_episodes=5)
    n_levels = len(cfg["dust"]["test_levels"])
    assert set(df["methode"]) == {"aleatoire", "glouton", "qlearning", "glouton_oracle"}
    assert len(df) == 4 * n_levels
    assert all(m in df and m + "_std" in df for m in METRICS)
    assert df["coverage"].between(0, 1).all()


def test_evaluation_is_reproducible():
    cfg = load_config()
    with tempfile.TemporaryDirectory() as tmp:
        d = _models_dir(tmp)
        a = run_evaluation(cfg, d, seeds=[0, 1], n_episodes=5)
        b = run_evaluation(cfg, d, seeds=[0, 1], n_episodes=5)
    assert a.equals(b)


def test_deterministic_baselines_have_zero_std_across_seeds():
    cfg = load_config()
    with tempfile.TemporaryDirectory() as tmp:
        df = run_evaluation(cfg, _models_dir(tmp), seeds=[0, 1], n_episodes=5)
    greedy = df[df["methode"] == "glouton"]
    assert (greedy["coverage_std"] == 0).all()


def test_missing_model_gives_a_clear_error():
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(FileNotFoundError, match="agents.train"):
            run_evaluation(load_config(), Path(tmp), seeds=[0], n_episodes=2)


def test_robustness_is_low_minus_high_coverage():
    cfg = load_config()
    with tempfile.TemporaryDirectory() as tmp:
        df = run_evaluation(cfg, _models_dir(tmp), seeds=[0], n_episodes=5)
    rob = robustness_table(df).set_index("methode")
    g = df[df["methode"] == "glouton"].set_index("niveau")["coverage"]
    assert np.isclose(rob.loc["glouton", "baisse"], g["low"] - g["high"])


def test_plot_is_written():
    cfg = load_config()
    with tempfile.TemporaryDirectory() as tmp:
        df = run_evaluation(cfg, _models_dir(tmp), seeds=[0], n_episodes=3)
        out = Path(tmp) / "h.png"
        plot_coverage(df, out)
        assert out.stat().st_size > 1000