import json
from pathlib import Path


class CheckpointManager:
    def __init__(self, file_path):
        self.file_path = Path(file_path)

    def save(self, trainer, completed_episodes, history, run_id=None):
        """Atomically save the current training progress as JSON."""
        self.file_path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint_data = {
            "run_id": run_id,
            "completed_episodes": completed_episodes,
            "epsilon": trainer.epsilon,
            "epsilon_min": trainer.epsilon_min,
            "epsilon_decay": trainer.epsilon_decay,
            "max_steps": trainer.max_steps,
            "learning_rate": trainer.agent.learning_rate,
            "discount_factor": trainer.agent.discount_factor,
            "q_table": [
                {
                    "state": list(state),
                    "values": values,
                }
                for state, values in trainer.agent.q_table.items()
            ],
            "history": history,
        }

        temporary_path = self.file_path.with_suffix(
            self.file_path.suffix + ".tmp"
        )

        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(checkpoint_data, file, indent=4)
            file.flush()

        temporary_path.replace(self.file_path)

    def load(self, trainer):
        """Restore a checkpoint into an existing trainer."""
        with self.file_path.open("r", encoding="utf-8") as file:
            checkpoint_data = json.load(file)

        trainer.epsilon = checkpoint_data["epsilon"]
        trainer.epsilon_min = checkpoint_data["epsilon_min"]
        trainer.epsilon_decay = checkpoint_data["epsilon_decay"]
        trainer.max_steps = checkpoint_data["max_steps"]

        trainer.agent.learning_rate = checkpoint_data["learning_rate"]
        trainer.agent.discount_factor = checkpoint_data["discount_factor"]

        trainer.agent.q_table = {
            tuple(entry["state"]): entry["values"]
            for entry in checkpoint_data["q_table"]
        }

        # Resume at a new episode boundary, not from a partially played board.
        trainer.current_state = None
        trainer.total_reward = 0
        trainer.steps = 0
        trainer.episode_active = False

        return checkpoint_data
