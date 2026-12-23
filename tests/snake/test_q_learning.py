
from games.snake.agents.q_learning import QLearning


def test_q_value_update():

    agent = QLearning(learning_rate=0.1, discount_factor=0.9)

    new_q = agent.update(
        current_q=2.0,
        reward=10,
        max_future_q=5.0
    )

    assert abs(new_q - 3.25) < 1e-9


def test_terminal_state_ignores_future_q():

    agent = QLearning(learning_rate=0.1, discount_factor=0.9)

    new_q = agent.update(
        current_q=2.0,
        reward=-10,
        max_future_q=5.0,
        done=True
    )

    assert abs(new_q - 0.8) < 1e-9
