
import json
from pathlib import Path


class CheckpointManager:
    def __init__(self, file_path):
        self.file_path = Path(file_path)

    def save(self, trainer, completed_episodes, history, run_id=None):
        """Save training progress and experiment configuration."""

        self.file_path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint_data = {
            "run_id": run_id,
            "completed_episodes": completed_episodes,
            "history": history,

            # Training configuration
            "config": {
                "episodes": trainer.config.episodes,
                "max_steps": trainer.max_steps,
                "learning_rate": trainer.agent.learning_rate,
                "discount_factor": trainer.agent.discount_factor,
                "epsilon": trainer.epsilon,
                "epsilon_min": trainer.epsilon_min,
                "epsilon_decay": trainer.epsilon_decay,
                "seed": trainer.config.seed,
            },

            # Current training state
            "epsilon": trainer.epsilon,

            # Learned Q-values
            "q_table": [
                {
                    "state": list(state),
                    "values": values,
                }
                for state, values in trainer.agent.q_table.items()
            ],
        }

        temporary_path = self.file_path.with_suffix(".tmp")

        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(checkpoint_data, file, indent=4)

        temporary_path.replace(self.file_path)

    def load(self, trainer):
        """Restore training progress and configuration."""

        with self.file_path.open("r", encoding="utf-8") as file:
            checkpoint_data = json.load(file)

        config_data = checkpoint_data["config"]

        # Restore configuration.
        trainer.config.episodes = config_data["episodes"]
        trainer.config.max_steps = config_data["max_steps"]
        trainer.config.learning_rate = config_data["learning_rate"]
        trainer.config.discount_factor = config_data["discount_factor"]
        trainer.config.epsilon = config_data["epsilon"]
        trainer.config.epsilon_min = config_data["epsilon_min"]
        trainer.config.epsilon_decay = config_data["epsilon_decay"]
        trainer.config.seed = config_data.get("seed")

        trainer.config.validate()

        # Restore effective trainer parameters.
        trainer.max_steps = config_data["max_steps"]
        trainer.epsilon = config_data["epsilon"]
        trainer.epsilon_min = config_data["epsilon_min"]
        trainer.epsilon_decay = config_data["epsilon_decay"]

        trainer.agent.learning_rate = config_data["learning_rate"]
        trainer.agent.discount_factor = config_data["discount_factor"]

        # Restore Q-table.
        trainer.agent.q_table = {
            tuple(entry["state"]): entry["values"]
            for entry in checkpoint_data["q_table"]
        }

        # Start at a fresh episode boundary.
        trainer.current_state = None
        trainer.total_reward = 0
        trainer.steps = 0
        trainer.episode_active = False

        return checkpoint_data
