import random
import json
from pathlib import Path
class QLearning:
    def __init__(
        self,
        learning_rate=0.1,
        discount_factor=0.9
    ):

        self.learning_rate = learning_rate
        self.discount_factor = discount_factor

        self.q_table = {}

    def get_q_values(self, state):

        state_key = tuple(state)

        if state_key not in self.q_table:
            self.q_table[state_key] = [0.0, 0.0, 0.0]

        return self.q_table[state_key]


    def update(self, current_q, reward, max_future_q, done=False):

        if done:
            target = reward
        else:
            target = reward + self.discount_factor * max_future_q

        new_q = current_q + self.learning_rate * (
            target - current_q
        )

        return new_q


    def choose_action(self, state, epsilon):

        q_values = self.get_q_values(state)

        if random.random() < epsilon:
            return random.randint(0, 2)

        return q_values.index(max(q_values))

    def save(self, file_path):
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        model_data = {
            "learning_rate": self.learning_rate,
            "discount_factor": self.discount_factor,
            "q_table": [
                {
                    "state": list(state),
                    "values": values
                }
                for state, values in self.q_table.items()
            ]
        }

        with file_path.open("w", encoding="utf-8") as file:
            json.dump(model_data, file, indent=4)

        print(f"Q-table saved to: {file_path}")


    def load(self, file_path):
        file_path = Path(file_path)

        with file_path.open("r", encoding="utf-8") as file:
            model_data = json.load(file)

        self.learning_rate = model_data["learning_rate"]
        self.discount_factor = model_data["discount_factor"]

        self.q_table = {
            tuple(entry["state"]): entry["values"]
            for entry in model_data["q_table"]
        }

        print(f"Q-table loaded from: {file_path}")