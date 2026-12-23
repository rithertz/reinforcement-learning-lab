
import pytest

from games.snake.agents.config import SnakeTrainingConfig


def test_default_configuration():
    config = SnakeTrainingConfig()

    assert config.episodes == 500
    assert config.max_steps == 1000
    assert config.learning_rate == 0.1
    assert config.discount_factor == 0.9
    assert config.epsilon == 1.0
    assert config.epsilon_min == 0.01
    assert config.epsilon_decay == 0.995
    assert config.seed is None


def test_valid_configuration():
    config = SnakeTrainingConfig(
        episodes=100,
        learning_rate=0.2,
        discount_factor=0.95,
        seed=42,
    )

    config.validate()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"episodes": 0},
        {"max_steps": 0},
        {"learning_rate": 0},
        {"learning_rate": 1.1},
        {"discount_factor": -0.1},
        {"discount_factor": 1.1},
        {"epsilon": -0.1},
        {"epsilon": 1.1},
        {"epsilon_min": -0.1},
        {"epsilon_min": 1.1},
        {"epsilon_decay": 0},
        {"epsilon_decay": 1.1},
        {"epsilon": 0.5, "epsilon_min": 0.8},
    ],
)
def test_invalid_configuration(kwargs):
    config = SnakeTrainingConfig(**kwargs)

    with pytest.raises(ValueError):
        config.validate()
