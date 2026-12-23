
import pytest

from games.snake.agents.actions import SnakeActions
from games.snake.settings import UP, RIGHT, DOWN, LEFT


@pytest.fixture
def actions():
    return SnakeActions()


@pytest.mark.parametrize(
    "direction, expected",
    [
        (UP, {
            SnakeActions.LEFT: LEFT,
            SnakeActions.STRAIGHT: UP,
            SnakeActions.RIGHT: RIGHT,
        }),
        (RIGHT, {
            SnakeActions.LEFT: UP,
            SnakeActions.STRAIGHT: RIGHT,
            SnakeActions.RIGHT: DOWN,
        }),
        (DOWN, {
            SnakeActions.LEFT: RIGHT,
            SnakeActions.STRAIGHT: DOWN,
            SnakeActions.RIGHT: LEFT,
        }),
        (LEFT, {
            SnakeActions.LEFT: DOWN,
            SnakeActions.STRAIGHT: LEFT,
            SnakeActions.RIGHT: UP,
        }),
    ],
)
def test_all_actions_for_each_direction(actions, direction, expected):
    for action, expected_direction in expected.items():
        assert actions.get_direction(action, direction) == expected_direction


def test_invalid_action_raises_error(actions):
    with pytest.raises(ValueError):
        actions.get_direction(3, RIGHT)
