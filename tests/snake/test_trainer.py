import pytest
from games.snake.agents.trainer import QLearningTrainer
from games.snake.agents.config import SnakeTrainingConfig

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


def test_start_episode_initializes_training():
    env = DummyEnvironment(done_after=5)
    trainer = QLearningTrainer(env=env)

    state = trainer.start_episode()

    assert state == env.observation
    assert trainer.episode_active is True
    assert trainer.steps == 0
    assert trainer.total_reward == 0


def test_train_step_performs_one_step():
    env = DummyEnvironment(done_after=5, reward=2)
    trainer = QLearningTrainer(env=env)

    trainer.start_episode()
    result = trainer.train_step()

    assert result["steps"] == 1
    assert result["reward"] == 2
    assert result["total_reward"] == 2
    assert result["episode_complete"] is False
    assert trainer.episode_active is True


def test_train_step_respects_max_steps():
    env = DummyEnvironment(done_after=None)
    trainer = QLearningTrainer(env=env, max_steps=3)

    trainer.start_episode()

    trainer.train_step()
    trainer.train_step()
    result = trainer.train_step()

    assert result["steps"] == 3
    assert result["done"] is False
    assert result["truncated"] is True
    assert result["episode_complete"] is True
    assert trainer.episode_active is False


def test_trainer_accepts_custom_configuration():
    config = SnakeTrainingConfig(
        episodes=200,
        max_steps=800,
        learning_rate=0.2,
        discount_factor=0.95,
        epsilon=0.8,
        epsilon_min=0.05,
        epsilon_decay=0.99,
    )

    trainer = QLearningTrainer(config=config)

    assert trainer.max_steps == 800
    assert trainer.agent.learning_rate == 0.2
    assert trainer.agent.discount_factor == 0.95
    assert trainer.epsilon == 0.8
    assert trainer.epsilon_min == 0.05
    assert trainer.epsilon_decay == 0.99


def test_trainer_uses_default_configuration():
    trainer = QLearningTrainer()

    assert trainer.max_steps == 1000
    assert trainer.agent.learning_rate == 0.1
    assert trainer.agent.discount_factor == 0.9
    assert trainer.epsilon == 1.0


def test_trainer_rejects_invalid_configuration():
    config = SnakeTrainingConfig(learning_rate=1.5)

    with pytest.raises(ValueError):
        QLearningTrainer(config=config)

def test_same_seed_produces_same_initial_random_actions():
    config1 = SnakeTrainingConfig(seed=42)
    trainer1 = QLearningTrainer(config=config1)

    state = [0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0]

    actions1 = [
        trainer1.agent.choose_action(state, 1.0)
        for _ in range(10)
    ]

    config2 = SnakeTrainingConfig(seed=42)
    trainer2 = QLearningTrainer(config=config2)

    actions2 = [
        trainer2.agent.choose_action(state, 1.0)
        for _ in range(10)
    ]

    assert actions1 == actions2