"""Tests de l'étape 3 : poussière (dust.py), branchement dans InspectionEnv et rendu."""
import matplotlib

matplotlib.use("Agg")  # pas de fenêtre pendant les tests

import numpy as np
import pytest

from env.dust import (dust_probability, inspection_succeeds, perceive_position,
                      sample_dust_level)
from env.inspection_env import DOWN, INSPECT, RIGHT, InspectionEnv, load_config
from env.render import plot_episode


def _dust_mask(size=5, dusty=((2, 2),)):
    mask = np.zeros((size, size), dtype=bool)
    for cell in dusty:
        mask[cell] = True
    return mask


# ------------------------------------------------------------------ dust.py
def test_dust_probability_is_clipped():
    assert dust_probability(0.5, 1.0) == 0.5
    assert dust_probability(0.8, 2.0) == 1.0
    assert dust_probability(-0.2, 1.0) == 0.0


def test_position_never_shifted_outside_dust():
    rng = np.random.default_rng(0)
    mask = _dust_mask()
    for _ in range(200):
        assert perceive_position((0, 0), mask, 1.0, rng) == (0, 0)


def test_position_never_shifted_when_air_is_clear():
    rng = np.random.default_rng(0)
    mask = _dust_mask()
    for _ in range(200):
        assert perceive_position((2, 2), mask, 0.0, rng) == (2, 2)


def test_position_always_shifted_by_one_cell_at_full_dust():
    rng = np.random.default_rng(1)
    mask = _dust_mask(dusty=((2, 2), (0, 0)))
    for pos in [(2, 2), (0, 0)]:  # milieu et coin : le décalage reste dans la grille
        for _ in range(200):
            seen = perceive_position(pos, mask, 1.0, rng)
            assert abs(seen[0] - pos[0]) + abs(seen[1] - pos[1]) == 1
            assert 0 <= seen[0] < 5 and 0 <= seen[1] < 5


def test_shift_frequency_is_proportional_to_dust_level():
    rng = np.random.default_rng(2)
    mask = _dust_mask()
    n = 4000
    for level in (0.25, 0.5, 0.75):
        shifted = sum(perceive_position((2, 2), mask, level, rng) != (2, 2) for _ in range(n))
        assert shifted / n == pytest.approx(level, abs=0.04)


def test_inspection_always_succeeds_outside_dust_or_clear_air():
    rng = np.random.default_rng(3)
    mask = _dust_mask()
    assert all(inspection_succeeds((0, 0), mask, 1.0, rng) for _ in range(200))
    assert all(inspection_succeeds((2, 2), mask, 0.0, rng) for _ in range(200))


def test_inspection_never_succeeds_in_dust_at_full_level():
    rng = np.random.default_rng(4)
    mask = _dust_mask()
    assert not any(inspection_succeeds((2, 2), mask, 1.0, rng) for _ in range(200))


def test_inspection_success_rate_decreases_with_dust_level():
    rng = np.random.default_rng(5)
    mask = _dust_mask()
    n = 4000
    rates = []
    for level in (0.2, 0.5, 0.8):
        ok = sum(inspection_succeeds((2, 2), mask, level, rng) for _ in range(n))
        rates.append(ok / n)
        assert ok / n == pytest.approx(1 - level, abs=0.04)
    assert rates[0] > rates[1] > rates[2]


def test_sample_dust_level_stays_in_range():
    rng = np.random.default_rng(6)
    levels = [sample_dust_level([0.1, 0.6], rng) for _ in range(500)]
    assert all(0.1 <= x <= 0.6 for x in levels)
    assert len(set(levels)) > 100  # vraiment tiré, pas constant


# ------------------------------------------------------- branchement dans l'env
def test_no_dust_level_gives_exact_position():
    env = InspectionEnv(dust_level=0.0)
    env.reset(seed=0)
    for action in [DOWN, RIGHT, DOWN, RIGHT, INSPECT]:
        env.step(action)
        assert env.perceived_path[-1] == env.pos


def test_perceived_position_differs_in_dust_zone():
    env = InspectionEnv(dust_level=1.0)
    env.reset(seed=0)
    env.dust[:] = True  # tout est poussiéreux : la position perçue est toujours décalée
    env.step(DOWN)
    assert env.perceived_path[-1] != env.pos


def test_start_cell_is_never_dusty():
    for seed in range(20):
        env = InspectionEnv(map_seed=seed)
        assert not env.dust[env.start]


def test_noise_is_reproducible_with_same_reset_seed():
    def run(seed):
        env = InspectionEnv(dust_level=0.8)
        obs, _ = env.reset(seed=seed)
        env.dust[:] = True
        seq = [obs]
        for action in [DOWN, RIGHT, DOWN, RIGHT, INSPECT, DOWN]:
            obs, *_ = env.step(action)
            seq.append(obs)
        return seq

    assert run(7) == run(7)
    assert run(7) != run(8)


def _env_on_first_point(dust_here: bool, dust_level: float):
    env = InspectionEnv(dust_level=dust_level)
    env.reset(seed=0)
    env.pos = env.points[0]
    env.dust[env.pos] = dust_here
    return env


def test_failed_inspection_in_dust_keeps_point_and_costs_battery():
    env = _env_on_first_point(dust_here=True, dust_level=1.0)
    battery_before = env.battery
    _, reward, terminated, _, info = env.step(INSPECT)
    assert not env.inspected[0]
    assert info["last_inspect_failed"] and info["failed_inspections"] == 1
    assert info["battery"] == battery_before - env.inspect_cost
    assert reward == pytest.approx(env.rewards["step"] + env.rewards.get("failed_inspect", 0.0))
    assert not terminated


def test_inspection_outside_dust_always_succeeds_even_at_full_level():
    env = _env_on_first_point(dust_here=False, dust_level=1.0)
    _, reward, _, _, info = env.step(INSPECT)
    assert env.inspected[0] and not info["last_inspect_failed"]
    assert reward >= env.rewards["point_inspected"] + env.rewards["step"] - 1e-9


def test_failed_flag_resets_on_next_step():
    env = _env_on_first_point(dust_here=True, dust_level=1.0)
    env.step(INSPECT)
    _, _, _, _, info = env.step(DOWN)
    assert not info["last_inspect_failed"]


def test_train_mode_samples_dust_level_in_range_at_each_reset():
    cfg = load_config()
    lo, hi = cfg["dust"]["train_range"]
    env = InspectionEnv(dust_level="train")
    levels = []
    for ep in range(30):
        _, info = env.reset(seed=ep)
        levels.append(info["dust_level"])
    assert all(lo <= x <= hi for x in levels)
    assert len(set(levels)) > 10


def test_reset_option_overrides_dust_level():
    env = InspectionEnv(dust_level="train")
    _, info = env.reset(seed=0, options={"dust_level": 0.9})
    assert info["dust_level"] == 0.9
    # un niveau fixe reste fixe aux resets suivants
    _, info = env.reset(seed=1)
    assert info["dust_level"] == 0.9


def test_invalid_dust_level_is_rejected():
    with pytest.raises(ValueError):
        InspectionEnv(dust_level=1.5)
    with pytest.raises(ValueError):
        InspectionEnv(dust_level="beaucoup")


def test_observation_stays_in_space_with_dust():
    env = InspectionEnv(dust_level="train")
    rng = np.random.default_rng(0)
    for ep in range(20):
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            assert env.observation_space.contains(obs)
            obs, _, terminated, truncated, _ = env.step(int(rng.integers(5)))
            done = terminated or truncated


# ---------------------------------------------------------------------- rendu
def test_path_is_recorded():
    env = InspectionEnv(dust_level=0.5)
    env.reset(seed=0)
    for action in [DOWN, RIGHT, INSPECT]:
        env.step(action)
    assert len(env.path) == 4 and env.path[0] == env.start
    assert len(env.perceived_path) == 4


def test_plot_episode_returns_figure_and_saves(tmp_path):
    env = InspectionEnv(dust_level=0.6)
    rng = np.random.default_rng(0)
    env.reset(seed=0)
    for _ in range(40):
        _, _, terminated, truncated, _ = env.step(int(rng.integers(5)))
        if terminated or truncated:
            break
    fig, ax = plot_episode(env, title="test")
    out = tmp_path / "trajet.png"
    fig.savefig(out)
    assert out.exists() and out.stat().st_size > 0
    import matplotlib.pyplot as plt
    plt.close(fig)