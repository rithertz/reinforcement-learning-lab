
from .environment import SnakeEnvironment
from .q_learning import QLearning


class QLearningTrainer:
    def __init__(
        self,
        env=None,
        agent=None,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        max_steps=5000,
    ):
        self.env = env if env is not None else SnakeEnvironment()
        self.agent = agent if agent is not None else QLearning()

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.max_steps = max_steps

        # Current episode information
        self.current_state = None
        self.total_reward = 0
        self.steps = 0
        self.episode_active = False

    def start_episode(self):
        """Initialize a new training episode."""
        if self.episode_active:
            raise RuntimeError("An episode is already running.")

        self.current_state = self.env.reset()
        self.total_reward = 0
        self.steps = 0
        self.episode_active = True

        return self.current_state

    def train_step(self):
        """Perform exactly one environment step and Q-learning update."""
        if not self.episode_active:
            raise RuntimeError("No active episode. Call start_episode() first.")

        state = self.current_state

        action = self.agent.choose_action(state, self.epsilon)

        next_state, reward, done = self.env.step(action)

        q_values = self.agent.get_q_values(state)
        current_q = q_values[action]

        if done:
            max_future_q = 0
        else:
            max_future_q = max(self.agent.get_q_values(next_state))

        new_q = self.agent.update(
            current_q,
            reward,
            max_future_q,
            done,
        )

        q_values[action] = new_q

        self.current_state = next_state
        self.total_reward += reward
        self.steps += 1

        truncated = self.steps >= self.max_steps and not done
        episode_complete = done or truncated

        if episode_complete:
            self.episode_active = False
            self.epsilon = max(
                self.epsilon_min,
                self.epsilon * self.epsilon_decay,
            )

        return {
            "reward": reward,
            "total_reward": self.total_reward,
            "score": self.env.game.score,
            "steps": self.steps,
            "epsilon": self.epsilon,
            "done": done,
            "truncated": truncated,
            "episode_complete": episode_complete,
        }

    def train_episode(self):
        """Train one complete episode using the incremental interface."""
        self.start_episode()

        while self.episode_active:
            result = self.train_step()

        return {
            "reward": result["total_reward"],
            "score": result["score"],
            "steps": result["steps"],
            "epsilon": result["epsilon"],
            "done": result["done"],
        }
