
from games.snake.agents.q_learning import QLearning


def test_exploitation_selects_highest_q_value():

    agent = QLearning()

    state = [0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0]

    agent.get_q_values(state)[:] = [2.5, 1.2, 4.8]

    action = agent.choose_action(state, epsilon=0)

    assert action == 2


def test_exploration_selects_valid_action():

    agent = QLearning()

    state = [0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0]

    for _ in range(100):
        action = agent.choose_action(state, epsilon=1)

        assert action in [0, 1, 2]
