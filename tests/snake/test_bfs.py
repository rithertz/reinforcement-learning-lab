
import pytest

from games.snake.agents.bfs_agent import BFSAgent
from games.snake.settings import GRID_WIDTH, GRID_HEIGHT, UP, RIGHT, DOWN, LEFT


@pytest.fixture
def agent():
    return BFSAgent()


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


def test_get_neighbors_returns_valid_adjacent_positions(agent):
    neighbors = agent.get_neighbors((5, 5))

    assert neighbors == [
        (5, 4),
        (6, 5),
        (5, 6),
        (4, 5),
    ]


def test_get_neighbors_respects_grid_boundaries(agent):
    neighbors = agent.get_neighbors((0, 0))

    assert neighbors == [(1, 0), (0, 1)]


def test_find_path_reaches_goal(agent):
    start = (5, 5)
    goal = (8, 5)

    path = agent.find_path(start, goal)

    assert path is not None
    assert path[0] == start
    assert path[-1] == goal

    for current, next_position in zip(path, path[1:]):
        distance = (
            abs(current[0] - next_position[0])
            + abs(current[1] - next_position[1])
        )
        assert distance == 1


def test_find_path_avoids_obstacles(agent):
    start = (5, 5)
    goal = (7, 5)
    obstacles = {(6, 5)}

    path = agent.find_path(start, goal, obstacles)

    assert path is not None
    assert path[-1] == goal
    assert not any(position in obstacles for position in path)


def test_find_path_returns_none_when_goal_is_unreachable(agent):
    start = (5, 5)
    goal = (7, 5)

    obstacles = {
        (6, 5),
        (7, 4),
        (7, 6),
        (8, 5),
    }

    path = agent.find_path(start, goal, obstacles)

    assert path is None


def test_find_tail_path_returns_path_to_tail(agent, sample_state):
    path = agent.find_tail_path(sample_state)

    assert path is not None
    assert path[0] == sample_state["head"]
    assert path[-1] == sample_state["snake"][-1]


def test_simulate_normal_movement(agent):
    snake = (
        (5, 5),
        (4, 5),
        (3, 5),
        (2, 5),
    )

    new_body = agent.simulate_move(
        snake_body=snake,
        direction=RIGHT,
        food_position=(10, 10),
    )

    assert new_body == (
        (6, 5),
        (5, 5),
        (4, 5),
        (3, 5),
    )

    assert len(new_body) == len(snake)


def test_simulate_eating_preserves_snake_length_growth(agent):
    snake = (
        (5, 5),
        (4, 5),
        (3, 5),
        (2, 5),
    )

    new_body = agent.simulate_move(
        snake_body=snake,
        direction=RIGHT,
        food_position=(6, 5),
    )

    assert new_body == (
        (6, 5),
        (5, 5),
        (4, 5),
        (3, 5),
        (2, 5),
    )

    assert len(new_body) == len(snake) + 1


def test_simulate_move_rejects_wall_collision(agent):
    snake = (
        (0, 5),
        (1, 5),
        (2, 5),
    )

    new_body = agent.simulate_move(
        snake_body=snake,
        direction=LEFT,
        food_position=(10, 10),
    )

    assert new_body is None


def test_simulate_move_rejects_body_collision(agent):
    snake = (
        (5, 5),
        (5, 6),
        (4, 6),
        (4, 5),
        (3, 5),
    )

    new_body = agent.simulate_move(
        snake_body=snake,
        direction=LEFT,
        food_position=(10, 10),
    )

    assert new_body is None


def test_simulate_move_allows_moving_into_vacating_tail(agent):
    snake = (
        (5, 5),
        (5, 6),
        (4, 6),
        (4, 5),
    )

    new_body = agent.simulate_move(
        snake_body=snake,
        direction=LEFT,
        food_position=(10, 10),
    )

    assert new_body is not None
    assert new_body[0] == (4, 5)


def test_time_aware_path_reaches_food(agent):
    snake = (
        (5, 5),
        (4, 5),
        (3, 5),
    )

    food = (7, 5)

    path = agent.find_time_aware_path(
        snake_body=snake,
        food_position=food,
    )

    assert path is not None
    assert len(path) > 0
    assert path[-1] == food


def test_calculate_free_space(agent):
    snake = (
        (5, 5),
        (4, 5),
        (3, 5),
    )

    free_space = agent.calculate_free_space(
        snake_body=snake,
        position=snake[0],
    )

    assert len(snake) < free_space
    assert free_space <= GRID_WIDTH * GRID_HEIGHT


def test_evaluate_moves_returns_legal_moves(agent):
    snake = (
        (5, 5),
        (4, 5),
        (3, 5),
    )

    evaluations = agent.evaluate_moves(
        snake_body=snake,
        food_position=(10, 10),
    )

    evaluated_directions = {
        result["direction"] for result in evaluations
    }

    assert evaluated_directions == {UP, RIGHT, DOWN}

    for result in evaluations:
        assert result["free_space"] > 0
        assert result["new_head"] is not None


def test_safe_food_action_moves_towards_food(agent, sample_state):
    action = agent.get_safe_food_action(sample_state)

    assert action == RIGHT


def test_best_survival_action_returns_legal_direction(agent, sample_state):
    action = agent.get_best_survival_action(sample_state)

    assert action in [UP, RIGHT, DOWN, LEFT]


def test_combined_action_returns_legal_direction(agent, sample_state):
    action = agent.get_combined_action(sample_state)

    assert action in [UP, RIGHT, DOWN, LEFT]


def test_get_action_returns_legal_direction(agent, sample_state):
    action = agent.get_action(sample_state)

    assert action in [UP, RIGHT, DOWN, LEFT]
