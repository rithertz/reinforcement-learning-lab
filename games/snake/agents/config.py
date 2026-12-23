
from dataclasses import dataclass


@dataclass
class SnakeTrainingConfig:
    # Training duration
    episodes: int = 500
    max_steps: int = 1000

    # Q-learning hyperparameters
    learning_rate: float = 0.1
    discount_factor: float = 0.9

    # Exploration settings
    epsilon: float = 1.0
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.995

    # Reproducibility
    seed: int | None = None

    def validate(self):
        if self.episodes <= 0:
            raise ValueError("episodes must be positive")

        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")

        if not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate must be between 0 and 1")

        if not 0 <= self.discount_factor <= 1:
            raise ValueError("discount_factor must be between 0 and 1")

        if not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon must be between 0 and 1")

        if not 0 <= self.epsilon_min <= 1:
            raise ValueError("epsilon_min must be between 0 and 1")

        if not 0 < self.epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be between 0 and 1")

        if self.epsilon_min > self.epsilon:
            raise ValueError(
                "epsilon_min cannot exceed initial epsilon"
            )
