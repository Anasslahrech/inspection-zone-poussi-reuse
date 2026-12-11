"""Tests de l'étape 5 : agent Q-learning et boucle d'entraînement."""
import tempfile
from pathlib import Path

import numpy as np

from agents.baselines import RandomAgent, evaluate_agent, run_episode
from agents.qlearning import QLearningAgent
from agents.train import distance_maps, potential, train_one_seed
from env.inspection_env import InspectionEnv, load_config


def test_table_shape_matches_observation_space():
    env = InspectionEnv()
    agent = QLearningAgent.from_config(load_config(), env.n_states, seed=0)
    assert agent.q.shape == (env.n_states, 5)
    assert not agent.q.any()


def test_update_follows_the_q_learning_formula():
    agent = QLearningAgent(10, alpha=0.1, gamma=0.9, seed=0)
    agent.q[4] = [0.0, 2.0, 1.0, 0.0, 0.0]
    agent.update(obs=1, action=3, reward=1.0, next_obs=4, terminated=False)
    assert np.isclose(agent.q[1, 3], 0.1 * (1.0 + 0.9 * 2.0))


def test_terminal_update_does_not_bootstrap():
    agent = QLearningAgent(10, alpha=0.5, gamma=0.9, seed=0)
    agent.q[4] = 100.0
    agent.update(obs=1, action=0, reward=2.0, next_obs=4, terminated=True)
    assert np.isclose(agent.q[1, 0], 1.0)


def test_epsilon_decays_linearly_then_stays_at_minimum():
    agent = QLearningAgent(10, epsilon_start=1.0, epsilon_end=0.05)
    assert agent.set_epsilon(0, 1000, 0.5) == 1.0
    assert np.isclose(agent.set_epsilon(250, 1000, 0.5), 0.525)
    assert np.isclose(agent.set_epsilon(500, 1000, 0.5), 0.05)
    assert np.isclose(agent.set_epsilon(999, 1000, 0.5), 0.05)


def test_greedy_mode_picks_best_action_and_breaks_ties_randomly():
    agent = QLearningAgent(10, seed=0)
    agent.q[2] = [0.0, 0.0, 5.0, 0.0, 0.0]
    agent.greedy = True
    assert all(agent.act(2) == 2 for _ in range(20))
    assert len({agent.act(7) for _ in range(200)}) == 5  # état inconnu : égalité


def test_save_and_load_roundtrip():
    agent = QLearningAgent(50, seed=0)
    agent.q[:] = np.random.default_rng(0).normal(size=agent.q.shape)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "models" / "q.npz"
        agent.save(path)
        loaded = QLearningAgent.load(path, seed=1)
    assert np.array_equal(agent.q, loaded.q)
    assert loaded.greedy and loaded.epsilon == 0.0


def test_training_is_reproducible_and_logs_every_episode():
    cfg = load_config()
    a1, log1 = train_one_seed(cfg, seed=3, n_episodes=30, progress=False)
    a2, log2 = train_one_seed(cfg, seed=3, n_episodes=30, progress=False)
    assert np.array_equal(a1.q, a2.q) and np.array_equal(log1, log2)
    assert log1.shape == (30, 6)
    lo, hi = cfg["dust"]["train_range"]
    assert ((log1[:, 4] >= lo) & (log1[:, 4] <= hi)).all()  # dust_level d'entraînement


def test_training_never_uses_test_dust_levels():
    cfg = load_config()
    _, log = train_one_seed(cfg, seed=0, n_episodes=50, progress=False)
    for level in cfg["dust"]["test_levels"].values():
        assert not np.isclose(log[:, 4], level).any()


def test_potential_is_zero_at_target_and_grows_with_progress():
    env = InspectionEnv(dust_level=0.0)
    env.reset(seed=0)
    maps = distance_maps(env)
    env.pos = env.points[0]
    assert potential(env, maps) == 0.0
    env.pos = env.start
    assert potential(env, maps) < 0
    env.inspected[:] = True
    assert potential(env, maps) == 0.0


def test_trained_agent_beats_random_in_clear_air():
    cfg = load_config()
    agent, _ = train_one_seed(cfg, seed=0, n_episodes=4000, progress=False)
    agent.greedy = True
    q = evaluate_agent(agent, 0.05, n_episodes=20, config=cfg)["mean"]
    r = evaluate_agent(RandomAgent(seed=0), 0.05, n_episodes=20, config=cfg)["mean"]
    assert q["coverage"] > r["coverage"]


def test_loaded_agent_is_compatible_with_run_episode():
    agent = QLearningAgent(InspectionEnv().n_states, seed=0)
    agent.greedy = True
    res = run_episode(InspectionEnv(), agent, seed=0)
    assert 0.0 <= res["coverage"] <= 1.0