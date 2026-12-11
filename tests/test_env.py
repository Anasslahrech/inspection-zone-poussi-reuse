"""Tests de InspectionEnv (étape 2 : sans poussière)."""
import copy

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from env.inspection_env import (DOWN, INSPECT, LEFT, RIGHT, UP, InspectionEnv,
                                generate_map, load_config, reachable_cells)


def make_env(map_seed=None, **env_overrides):
    cfg = copy.deepcopy(load_config())
    cfg["env"].update(env_overrides)
    env = InspectionEnv(cfg, map_seed=map_seed, render_mode="ansi")
    env.reset()
    return env


# ------------------------------------------------------------------ carte (F1)
def test_same_seed_same_map():
    cfg = load_config()["env"]
    a, b = generate_map(cfg, 7), generate_map(cfg, 7)
    assert np.array_equal(a["obstacles"], b["obstacles"])
    assert np.array_equal(a["dust"], b["dust"])
    assert a["points"] == b["points"]


def test_different_seeds_give_different_maps():
    cfg = load_config()["env"]
    maps = [generate_map(cfg, s) for s in range(5)]
    assert any(not np.array_equal(maps[0]["obstacles"], m["obstacles"]) for m in maps[1:])


@pytest.mark.parametrize("seed", range(30))
def test_map_respects_config_ranges_and_is_reachable(seed):
    cfg = load_config()["env"]
    m = generate_map(cfg, seed)
    n_cells = cfg["grid_size"] ** 2
    assert cfg["n_points"][0] <= len(m["points"]) <= cfg["n_points"][1]
    assert round(cfg["obstacle_ratio"][0] * n_cells) <= m["obstacles"].sum() <= round(cfg["obstacle_ratio"][1] * n_cells)
    assert round(cfg["dust_ratio"][0] * n_cells) <= m["dust"].sum() <= round(cfg["dust_ratio"][1] * n_cells)
    assert not m["obstacles"][m["start"]]
    reachable = set(reachable_cells(m["obstacles"], m["start"]))
    assert len(set(m["points"])) == len(m["points"])
    for p in m["points"]:
        assert p in reachable and p != m["start"]
    assert not (m["dust"] & m["obstacles"]).any()


# --------------------------------------------------------------- reset / espaces
def test_reset_returns_valid_observation():
    env = make_env()
    obs, info = env.reset()
    assert env.observation_space.contains(obs)
    assert info["battery"] == 100 and info["coverage"] == 0.0 and info["collisions"] == 0


def test_state_space_size_matches_spec():
    env = make_env()
    assert env.n_states == 128_000  # 100 cases x 2^8 x 5 paliers


def test_state_encoding_distinguishes_position_mask_battery():
    env = make_env()
    base = env._encode((0, 0))
    assert env._encode((0, 1)) != base
    env.inspected[0] = True
    assert env._encode((0, 0)) != base
    env.inspected[0] = False
    env.battery = 50
    assert env._encode((0, 0)) != base


def test_battery_levels():
    env = make_env()
    for battery, level in [(100, 4), (81, 4), (80, 3), (21, 1), (20, 0), (1, 0)]:
        env.battery = battery
        assert env._battery_level() == level


# -------------------------------------------------------------------- récompenses
def test_wall_collision():
    env = make_env()
    _, reward, terminated, truncated, info = env.step(UP)  # départ (0,0) : mur au-dessus
    assert reward == pytest.approx(-0.1 - 5)
    assert info["position"] == (0, 0) and info["collisions"] == 1
    assert info["battery"] == 99 and not terminated and not truncated


def test_obstacle_collision():
    env = make_env()
    env.obstacles[0, 1] = True
    _, reward, *_ = env.step(RIGHT)
    assert reward == pytest.approx(-5.1)
    assert env.pos == (0, 0)


def test_terminate_on_collision_option():
    env = make_env(terminate_on_collision=True)
    _, _, terminated, _, _ = env.step(LEFT)
    assert terminated


def test_free_move():
    env = make_env()
    env.obstacles[1, 0] = False
    env.dust[:] = False
    _, reward, *_ , info = env.step(DOWN)
    assert reward == pytest.approx(-0.1)
    assert info["position"] == (1, 0)


def test_inspect_empty_cell():
    env = make_env()
    assert env.pos not in env.points  # le départ n'est jamais un point
    _, reward, *_ = env.step(INSPECT)
    assert reward == pytest.approx(-0.1 - 1)


def test_inspect_point_once():
    env = make_env()
    env.pos = env.points[0]
    _, reward, *_ = env.step(INSPECT)
    assert reward == pytest.approx(-0.1 + 10)
    assert env.inspected[0]
    _, reward, *_ = env.step(INSPECT)  # déjà inspecté
    assert reward == pytest.approx(-0.1 - 1)


def test_enter_dust_penalty_only_on_entry():
    env = make_env()
    env.dust[:] = False
    env.obstacles[0, 1] = env.obstacles[0, 2] = False
    env.dust[0, 1] = env.dust[0, 2] = True
    _, reward, *_ = env.step(RIGHT)  # (0,0) -> (0,1) : entrée
    assert reward == pytest.approx(-0.1 - 0.5)
    _, reward, *_ = env.step(RIGHT)  # (0,1) -> (0,2) : déjà dans la poussière
    assert reward == pytest.approx(-0.1)


# ------------------------------------------------------------------ fin d'épisode (F3)
def test_all_points_inspected_terminates_with_bonus():
    env = make_env(n_points=[1, 1])
    env.pos = env.points[0]
    _, reward, terminated, truncated, info = env.step(INSPECT)
    assert terminated and not truncated
    assert reward == pytest.approx(-0.1 + 10 + 20)
    assert info["coverage"] == 1.0


def test_battery_empty_terminates_with_penalty():
    env = make_env(battery_max=2)
    env.step(UP)
    _, reward, terminated, _, info = env.step(UP)
    assert terminated and info["battery"] == 0
    assert reward == pytest.approx(-0.1 - 5 - 10)


def test_step_limit_truncates():
    env = make_env(max_steps=3)
    for _ in range(2):
        _, _, terminated, truncated, _ = env.step(UP)
        assert not terminated and not truncated
    _, _, terminated, truncated, _ = env.step(UP)
    assert truncated and not terminated


def test_step_after_end_requires_reset():
    env = make_env(max_steps=1)
    env.step(UP)
    with pytest.raises(RuntimeError):
        env.step(UP)
    env.reset()
    env.step(UP)


def test_invalid_action_rejected():
    env = make_env()
    with pytest.raises(ValueError):
        env.step(9)


def test_map_stays_fixed_across_resets():
    env = make_env()
    obstacles, points = env.obstacles.copy(), list(env.points)
    env.reset(seed=123)
    assert np.array_equal(obstacles, env.obstacles) and points == env.points


def test_reset_option_changes_map():
    env = make_env()
    env.reset(options={"map_seed": 999})
    assert env.map_seed == 999


# ----------------------------------------------------------- épisodes aléatoires
def test_random_rollouts_keep_invariants():
    env = make_env()
    rng = np.random.default_rng(0)
    for ep in range(30):
        obs, info = env.reset(seed=ep)
        for t in range(env.max_steps + 5):
            obs, reward, terminated, truncated, info = env.step(int(rng.integers(5)))
            assert env.observation_space.contains(obs)
            assert 0.0 <= info["coverage"] <= 1.0
            assert 0 <= info["battery"] <= env.battery_max
            if terminated or truncated:
                break
        else:
            pytest.fail("L'épisode ne se termine pas")
        assert info["steps"] <= env.max_steps


def test_render_ascii():
    env = make_env()
    text = env.render()
    assert text.count("\n") == env.size - 1
    assert text.count("A") == 1
    assert text.count("P") == env.n_points


def test_gymnasium_env_checker():
    env = InspectionEnv(load_config())
    check_env(env, skip_render_check=True)
