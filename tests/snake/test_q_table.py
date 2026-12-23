
from games.snake.agents.q_learning import QLearning


def test_new_state_initializes_three_q_values():
    agent = QLearning()

    state = [0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0]

    q_values = agent.get_q_values(state)

    assert q_values == [0.0, 0.0, 0.0]
    assert len(q_values) == 3


def test_different_states_have_independent_q_values():
    agent = QLearning()

    state_a = [0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0]
    state_b = [1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0]

    agent.get_q_values(state_a)[1] = 2.5

    assert agent.get_q_values(state_a) == [0.0, 2.5, 0.0]
    assert agent.get_q_values(state_b) == [0.0, 0.0, 0.0]


def test_q_table_tracks_number_of_states():
    agent = QLearning()

    state_a = [0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0]
    state_b = [1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0]

    agent.get_q_values(state_a)
    agent.get_q_values(state_b)

    assert len(agent.q_table) == 2


def test_same_state_reuses_existing_q_values():
    agent = QLearning()

    state = [0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0]

    first = agent.get_q_values(state)
    first[0] = 3.5

    second = agent.get_q_values(state)

    assert second == [3.5, 0.0, 0.0]
    assert len(agent.q_table) == 1
