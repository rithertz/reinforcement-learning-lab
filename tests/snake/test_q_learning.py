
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

def test_save_and_load_q_table(tmp_path):
    from games.snake.agents.q_learning import QLearning

    agent = QLearning(learning_rate=0.2, discount_factor=0.95)

    state = (0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0)
    agent.q_table[state] = [1.5, 2.5, 3.5]

    file_path = tmp_path / "models" / "snake_q_table.json"
    agent.save(file_path)

    loaded_agent = QLearning()
    loaded_agent.load(file_path)

    assert loaded_agent.learning_rate == 0.2
    assert loaded_agent.discount_factor == 0.95
    assert loaded_agent.q_table == agent.q_table


def test_save_creates_missing_directory(tmp_path):
    from games.snake.agents.q_learning import QLearning

    agent = QLearning()
    file_path = tmp_path / "new_folder" / "model.json"

    agent.save(file_path)

    assert file_path.exists()