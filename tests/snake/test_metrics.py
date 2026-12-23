
import pytest

from games.snake.agents.metrics import calculate_training_metrics


def test_calculate_training_metrics():
    history = [
        {
            "score": 100,
            "reward": 10,
            "steps": 200,
            "epsilon": 0.9,
        },
        {
            "score": 200,
            "reward": 20,
            "steps": 300,
            "epsilon": 0.8,
        },
        {
            "score": 300,
            "reward": 30,
            "steps": 400,
            "epsilon": 0.7,
        },
    ]

    result = calculate_training_metrics(
        history,
        training_duration=12.5,
    )

    assert result["episodes_completed"] == 3
    assert result["average_score"] == 200
    assert result["best_score"] == 300
    assert result["average_reward"] == 20
    assert result["average_steps"] == 300
    assert result["final_epsilon"] == 0.7
    assert result["average_score_last_50"] == 200
    assert result["average_reward_last_50"] == 20
    assert result["training_duration_seconds"] == 12.5


def test_metrics_reject_empty_history():
    with pytest.raises(ValueError):
        calculate_training_metrics([])
