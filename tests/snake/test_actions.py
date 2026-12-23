from games.snake.agents.actions import SnakeActions
from games.snake.settings import UP, RIGHT, DOWN, LEFT

actions = SnakeActions()

directions = {
    "UP": UP,
    "RIGHT": RIGHT,
    "DOWN": DOWN,
    "LEFT": LEFT
}

for name, direction in directions.items():

    print(f"\nCurrently moving: {name}")

    for action in range(3):
        new_direction = actions.get_direction(action, direction)

        print(f"Action {action}: {new_direction}")