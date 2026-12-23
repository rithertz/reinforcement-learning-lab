from games.snake.game import SnakeGame
from games.snake.agents.state import SnakeStateEncoder

game = SnakeGame()
encoder = SnakeStateEncoder()

state = game.get_state()

observation = encoder.encode(state)

print("Snake head:", state["head"])
print("Snake direction:", state["direction"])
print("Food position:", state["food"])

print("\nEncoded observation:")
print(observation)

print("\nNumber of features:", len(observation))