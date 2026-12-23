
from games.snake.agents.trainer import QLearningTrainer


def test_training_episode_runs():

    trainer = QLearningTrainer(max_steps=500)

    initial_epsilon = trainer.epsilon

    result = trainer.train_episode()

    assert isinstance(result, dict)
    assert result["steps"] > 0
    assert result["steps"] <= 500
    assert 0 <= result["epsilon"] < initial_epsilon
    assert result["done"] in [True, False]


def test_q_values_are_updated():

    trainer = QLearningTrainer(max_steps=500)

    trainer.train_episode()

    # At least one state should have been encountered.
    assert len(trainer.agent.q_table) > 0
