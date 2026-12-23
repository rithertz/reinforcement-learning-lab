
import pytest

from games.snake.agents.state import SnakeStateEncoder
from games.snake.settings import UP, RIGHT, DOWN, LEFT


@pytest.fixture
def encoder():
    return SnakeStateEncoder()


@pytest.fixture
def sample_state():
    return {
        "snake": [(5, 5), (4, 5), (3, 5)],
        "head": (5, 5),
        "direction": RIGHT,
        "food": (8, 5),
        "score": 0,
        "game_over": False,
        "won": False,
    }


def test_observation_has_11_features(encoder, sample_state):
    observation = encoder.encode(sample_state)

    assert len(observation) == 11
    assert all(feature in (0, 1) for feature in observation)


@pytest.mark.parametrize(
    "direction, expected",
    [
        (UP, [1, 0, 0, 0]),
        (DOWN, [0, 1, 0, 0]),
        (LEFT, [0, 0, 1, 0]),
        (RIGHT, [0, 0, 0, 1]),
    ],
)
def test_direction_features(encoder, direction, expected):
    assert encoder.get_direction_features(direction) == expected


def test_food_features(encoder):
    head = (5, 5)
    food = (8, 3)

    assert encoder.get_food_features(head, food) == [0, 1, 1, 0]


def test_danger_features_detect_wall(encoder):
    snake = [(0, 5), (1, 5), (2, 5)]

    # Moving left while facing left would hit the left wall.
    danger = encoder.get_danger_features(snake, LEFT, (8, 8))

    assert danger == [1, 0, 0]
