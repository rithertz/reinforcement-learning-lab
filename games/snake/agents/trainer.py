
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
        max_steps=5000
    ):

        self.env = env if env is not None else SnakeEnvironment()
        self.agent = agent if agent is not None else QLearning()

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.max_steps = max_steps

    def train_episode(self):

        state = self.env.reset()

        total_reward = 0
        steps = 0

        for _ in range(self.max_steps):

            # Choose an action
            action = self.agent.choose_action(
                state, self.epsilon
            )

            # Execute the action
            next_state, reward, done = self.env.step(action)

            # Get current and future Q-values
            q_values = self.agent.get_q_values(state)
            current_q = q_values[action]

            if done:
                max_future_q = 0
            else:
                max_future_q = max(
                    self.agent.get_q_values(next_state)
                )

            # Update the selected action's Q-value
            new_q = self.agent.update(
                current_q,
                reward,
                max_future_q,
                done
            )

            q_values[action] = new_q

            state = next_state
            total_reward += reward
            steps += 1

            if done:
                break

        # Reduce exploration after each episode
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

        return {
            "reward": total_reward,
            "score": self.env.game.score,
            "steps": steps,
            "epsilon": self.epsilon,
            "done": self.env.game.game_over
        }
