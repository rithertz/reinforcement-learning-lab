
import json

from games.snake.agents.checkpoint import CheckpointManager
from games.snake.agents.q_learning import QLearning
from games.snake.agents.trainer import QLearningTrainer


def test_save_and_load_checkpoint(tmp_path):
    agent = QLearning()
    trainer = QLearningTrainer(agent=agent)

    agent.get_q_values([1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])

    trainer.epsilon = 0.45

    history = [
        {
            "reward": 10,
            "score": 20,
            "steps": 100,
            "epsilon": 0.45,
            "done": True,
        }
    ]

    manager = CheckpointManager(tmp_path / "checkpoint.json")

    manager.save(trainer, completed_episodes=1, history=history)

    new_trainer = QLearningTrainer()
    new_manager = CheckpointManager(tmp_path / "checkpoint.json")

    checkpoint = new_manager.load(new_trainer)

    assert new_trainer.epsilon == 0.45
    assert new_trainer.agent.q_table == trainer.agent.q_table
    assert checkpoint["completed_episodes"] == 1
    assert checkpoint["history"] == history


def test_checkpoint_preserves_hyperparameters(tmp_path):
    agent = QLearning(
        learning_rate=0.2,
        discount_factor=0.95,
    )

    trainer = QLearningTrainer(
        agent=agent,
        epsilon=0.6,
        epsilon_min=0.05,
        epsilon_decay=0.99,
    )

    manager = CheckpointManager(tmp_path / "checkpoint.json")

    manager.save(trainer, completed_episodes=10, history=[])

    restored = QLearningTrainer()

    manager.load(restored)

    assert restored.agent.learning_rate == 0.2
    assert restored.agent.discount_factor == 0.95
    assert restored.epsilon == 0.6
    assert restored.epsilon_min == 0.05
    assert restored.epsilon_decay == 0.99


def test_checkpoint_file_contains_expected_data(tmp_path):
    trainer = QLearningTrainer()

    manager = CheckpointManager(tmp_path / "checkpoint.json")

    manager.save(trainer, completed_episodes=25, history=[])

    with (tmp_path / "checkpoint.json").open(
        encoding="utf-8"
    ) as file:
        data = json.load(file)

    assert data["completed_episodes"] == 25
    assert "q_table" in data
    assert "epsilon" in data
    assert "history" in data
