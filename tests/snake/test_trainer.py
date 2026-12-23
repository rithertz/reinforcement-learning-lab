
from games.snake.agents.trainer import QLearningTrainer


class DummyGame:
    def __init__(self):
        self.score = 0
        self.game_over = False


class DummyEnvironment:
    def __init__(self, done_after=1, reward=1):
        self.game = DummyGame()
        self.done_after = done_after
        self.reward = reward
        self.steps = 0

        self.observation = [0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0]

    def reset(self):
        self.steps = 0
        self.game.game_over = False
        self.game.score = 0
        return self.observation.copy()

    def step(self, action):
        self.steps += 1

        done = (
            self.done_after is not None
            and self.steps >= self.done_after
        )

        self.game.game_over = done

        return self.observation.copy(), self.reward, done


def test_training_episode_runs():
    env = DummyEnvironment(done_after=5)
    trainer = QLearningTrainer(env=env, max_steps=500)

    initial_epsilon = trainer.epsilon

    result = trainer.train_episode()

    assert isinstance(result, dict)
    assert result["steps"] == 5
    assert result["epsilon"] < initial_epsilon
    assert result["done"] is True


def test_q_values_are_actually_updated():
    env = DummyEnvironment(done_after=1, reward=1)
    trainer = QLearningTrainer(env=env)

    state = env.observation

    # Q-values should initially be zero.
    assert trainer.agent.get_q_values(state) == [0.0, 0.0, 0.0]

    trainer.train_episode()

    # With epsilon=1, the chosen action is random.
    # The terminal reward is positive, so its Q-value must increase.
    q_values = trainer.agent.get_q_values(state)

    assert any(value > 0 for value in q_values)


def test_epsilon_decays_after_episode():
    env = DummyEnvironment()
    trainer = QLearningTrainer(
        env=env,
        epsilon=1.0,
        epsilon_decay=0.5,
        epsilon_min=0.01,
    )

    trainer.train_episode()

    assert trainer.epsilon == 0.5


def test_epsilon_never_drops_below_minimum():
    env = DummyEnvironment()
    trainer = QLearningTrainer(
        env=env,
        epsilon=0.02,
        epsilon_decay=0.5,
        epsilon_min=0.01,
    )

    trainer.train_episode()

    assert trainer.epsilon == 0.01

    trainer.train_episode()

    assert trainer.epsilon == 0.01


def test_episode_respects_max_steps():
    env = DummyEnvironment(done_after=None)
    trainer = QLearningTrainer(
        env=env,
        max_steps=3,
    )

    result = trainer.train_episode()

    assert result["steps"] == 3
    assert result["done"] is False
