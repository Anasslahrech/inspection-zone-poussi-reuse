"""Tests de l'étape 4 : baselines aléatoire et gloutonne, boucle d'évaluation."""
import numpy as np
import pytest

from agents.baselines import GreedyAgent, RandomAgent, evaluate_agent, run_episode
from env.inspection_env import INSPECT, InspectionEnv


def test_random_agent_actions_are_valid_and_reproducible():
    a, b = RandomAgent(seed=3), RandomAgent(seed=3)
    seq_a = [a.act(0) for _ in range(100)]
    assert seq_a == [b.act(0) for _ in range(100)]
    assert set(seq_a) <= set(range(5)) and len(set(seq_a)) == 5


def test_greedy_inspects_when_standing_on_a_pending_point():
    env = InspectionEnv()
    env.reset(seed=0)
    env.pos = env.points[0]
    obs = env._encode(env.pos)
    assert GreedyAgent().act(obs, env) == INSPECT
    assert GreedyAgent(use_true_position=True).act(obs, env) == INSPECT


def test_decode_position_matches_encoding():
    env = InspectionEnv()
    env.reset(seed=0)
    for pos in [(0, 0), (3, 7), (9, 9)]:
        assert GreedyAgent.decode_position(env._encode(pos), env) == pos


def test_greedy_never_collides_and_covers_everything_without_dust():
    for agent in (GreedyAgent(), GreedyAgent(use_true_position=True)):
        _check_no_dust(agent)


def _check_no_dust(agent):
    for map_seed in range(10):
        env = InspectionEnv(map_seed=map_seed, dust_level=0.0)
        res = run_episode(env, agent, seed=0)
        assert res["collisions"] == 0
        assert res["coverage"] == 1.0 and res["success"]


def test_greedy_takes_a_shortest_path_to_the_nearest_point():
    env = InspectionEnv(dust_level=0.0)
    env.reset(seed=0)
    # BFS indépendant : distance jusqu'au point le plus proche
    from collections import deque
    dist = {env.start: 0}
    q = deque([env.start])
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            n = (r + dr, c + dc)
            if (0 <= n[0] < env.size and 0 <= n[1] < env.size
                    and not env.obstacles[n] and n not in dist):
                dist[n] = dist[(r, c)] + 1
                q.append(n)
    nearest = min(dist[p] for p in env.points)
    agent = GreedyAgent(use_true_position=True)
    obs = env._encode(env.pos)
    for _ in range(nearest):
        obs, *_ = env.step(agent.act(obs, env))
    assert env.pos in env.points
    assert agent.act(obs, env) == INSPECT


def test_greedy_retries_failed_inspections_in_dust():
    env = InspectionEnv(dust_level=0.9)
    env.reset(seed=1)
    env.dust[:] = True
    env.pos = env.points[0]
    agent = GreedyAgent(use_true_position=True)
    for _ in range(100):
        if env.inspected[0]:
            break
        env.step(agent.act(env._encode(env.pos), env))
    assert env.inspected[0] and env.failed_inspections >= 1


def test_run_episode_returns_expected_metrics():
    res = run_episode(InspectionEnv(), RandomAgent(seed=0), seed=0)
    assert {"coverage", "collisions", "steps", "battery_left", "total_reward",
            "failed_inspections", "success"} <= set(res)
    assert 0.0 <= res["coverage"] <= 1.0 and res["battery_left"] >= 0


def test_evaluate_agent_is_reproducible():
    r1 = evaluate_agent(RandomAgent(seed=5), 0.5, n_episodes=10)
    r2 = evaluate_agent(RandomAgent(seed=5), 0.5, n_episodes=10)
    assert r1["mean"] == r2["mean"]
    assert len(r1["episodes"]) == 10


def test_greedy_beats_random_on_coverage_at_every_test_level():
    from env.inspection_env import load_config
    for level in load_config()["dust"]["test_levels"].values():
        rnd = evaluate_agent(RandomAgent(seed=0), level, n_episodes=30)["mean"]["coverage"]
        grd = evaluate_agent(GreedyAgent(), level, n_episodes=30)["mean"]["coverage"]
        assert grd > rnd


def test_greedy_coverage_drops_with_dust():
    low = evaluate_agent(GreedyAgent(), 0.0, n_episodes=40)["mean"]
    high = evaluate_agent(GreedyAgent(), 0.9, n_episodes=40)["mean"]
    assert high["coverage"] < low["coverage"]
    assert high["collisions"] > low["collisions"]


def test_oracle_greedy_is_an_upper_bound_for_noisy_greedy():
    noisy = evaluate_agent(GreedyAgent(), 0.9, n_episodes=40)["mean"]
    oracle = evaluate_agent(GreedyAgent(use_true_position=True), 0.9, n_episodes=40)["mean"]
    assert oracle["coverage"] >= noisy["coverage"]
    assert oracle["collisions"] == 0