
from ..game import SnakeGame
from .state import SnakeStateEncoder
from .actions import SnakeActions
from .rewards import SnakeRewards


class SnakeEnvironment:

    def __init__(self):

        self.game = SnakeGame()
        self.encoder = SnakeStateEncoder()
        self.actions = SnakeActions()
        self.rewards = SnakeRewards()

        self.previous_state = None

    def reset(self):

        state = self.game.reset()
        self.previous_state = state

        return self.encoder.encode(state)

    def step(self, action):

        old_state = self.previous_state

        direction = self.actions.get_direction(
            action,
            old_state["direction"]
        )

        new_state, done = self.game.step(direction)

        reward = self.rewards.calculate_reward(
            old_state,
            new_state,
            done
        )

        observation = self.encoder.encode(new_state)

        self.previous_state = new_state

        return observation, reward, done
