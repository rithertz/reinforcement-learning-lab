
import pytest

from games.snake.agents.rewards import SnakeRewards


@pytest.fixture
def rewards():
    return SnakeRewards()


def test_reward_for_moving_closer_to_food(rewards):
    old_state = {
        "head": (10, 10),
        "food": (15, 10),
        "score": 0,
    }

    new_state = {
        "head": (11, 10),
        "food": (15, 10),
        "score": 0,
    }

    reward = rewards.calculate_reward(old_state, new_state, False)

    assert reward == rewards.CLOSER_REWARD


def test_penalty_for_moving_farther_from_food(rewards):
    old_state = {
        "head": (10, 10),
        "food": (15, 10),
        "score": 0,
    }

    new_state = {
        "head": (9, 10),
        "food": (15, 10),
        "score": 0,
    }

    reward = rewards.calculate_reward(old_state, new_state, False)

    assert reward == rewards.FARTHER_PENALTY


def test_reward_for_eating_food(rewards):
    old_state = {
        "head": (14, 10),
        "food": (15, 10),
        "score": 0,
    }

    new_state = {
        "head": (15, 10),
        "food": (20, 20),
        "score": 10,
    }

    reward = rewards.calculate_reward(old_state, new_state, False)

    assert reward == rewards.FOOD_REWARD


def test_penalty_for_dying(rewards):
    old_state = {
        "head": (10, 10),
        "food": (15, 10),
        "score": 0,
    }

    new_state = {
        "head": (11, 10),
        "food": (15, 10),
        "score": 0,
    }

    reward = rewards.calculate_reward(old_state, new_state, True)

    assert reward == rewards.DEATH_PENALTY


def test_no_reward_when_distance_is_unchanged(rewards):
    old_state = {
        "head": (10, 10),
        "food": (15, 10),
        "score": 0,
    }

    new_state = {
        "head": (10, 10),
        "food": (15, 10),
        "score": 0,
    }

    reward = rewards.calculate_reward(old_state, new_state, False)

    assert reward == rewards.DEFAULT_REWARD
