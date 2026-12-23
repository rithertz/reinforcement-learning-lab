
from games.snake.agents.environment import SnakeEnvironment


def test_reset_returns_valid_observation():
    env = SnakeEnvironment()

    observation = env.reset()

    assert isinstance(observation, list)
    assert len(observation) == 11
    assert all(feature in (0, 1) for feature in observation)


def test_reset_initializes_game():
    env = SnakeEnvironment()

    env.reset()

    assert env.previous_state is not None
    assert env.game.game_over is False
    assert env.game.score == 0


def test_step_returns_expected_values():
    env = SnakeEnvironment()
    env.reset()

    observation, reward, done = env.step(1)

    assert isinstance(observation, list)
    assert len(observation) == 11
    assert isinstance(reward, (int, float))
    assert isinstance(done, bool)


def test_step_updates_previous_state():
    env = SnakeEnvironment()
    env.reset()

    env.step(1)

    assert env.previous_state == env.game.get_state()


def test_environment_supports_multiple_steps():
    env = SnakeEnvironment()
    env.reset()

    for _ in range(10):
        observation, reward, done = env.step(1)

        assert len(observation) == 11
        assert isinstance(reward, (int, float))
        assert isinstance(done, bool)

        if done:
            break

    assert env.previous_state is not None
