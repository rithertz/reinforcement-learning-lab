
# games/snake/game.py

import random
from collections import deque

from .settings import (
    GRID_WIDTH,
    GRID_HEIGHT,
    INITIAL_SNAKE_LENGTH,
    UP,
    RIGHT,
    DOWN,
    LEFT,
)


class Snake:
    """Represents the snake and handles its movement."""

    def __init__(self, initial_position, initial_length=3):
        self.body = deque(
            [
                (initial_position[0] - i, initial_position[1])
                for i in range(initial_length)
            ]
        )

        self.direction = RIGHT
        self.next_direction = RIGHT

    @property
    def head(self):
        return self.body[0]

    def change_direction(self, new_direction):
        """Change direction unless it is directly opposite."""

        if new_direction == (
            -self.direction[0],
            -self.direction[1],
        ):
            return

        self.next_direction = new_direction

    def move(self, grow=False):
        """Move one grid cell in the current direction."""

        self.direction = self.next_direction

        new_head = (
            self.head[0] + self.direction[0],
            self.head[1] + self.direction[1],
        )

        self.body.appendleft(new_head)

        if not grow:
            self.body.pop()


class Food:
    """Handles food position and spawning."""

    def __init__(self):
        self.position = None

    def spawn(self, occupied_positions):
        """Spawn food in an unoccupied grid cell."""

        available_positions = [
            (x, y)
            for x in range(GRID_WIDTH)
            for y in range(GRID_HEIGHT)
            if (x, y) not in occupied_positions
        ]

        if not available_positions:
            self.position = None
            return

        self.position = random.choice(available_positions)


class SnakeGame:
    """Core Snake game environment, independent of Pygame."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Initialize a new game."""

        center = (GRID_WIDTH // 2, GRID_HEIGHT // 2)

        self.snake = Snake(
            center,
            INITIAL_SNAKE_LENGTH,
        )

        self.food = Food()
        self.food.spawn(self.snake.body)

        self.score = 0
        self.game_over = False
        self.won = False

        return self.get_state()

    def is_wall_collision(self, position):
        """Check whether a position is outside the grid."""

        x, y = position

        return (
            x < 0
            or x >= GRID_WIDTH
            or y < 0
            or y >= GRID_HEIGHT
        )

    def is_self_collision(self, position, eating=False):
        """Check whether the snake hits its own body."""

        # If not eating, the tail vacates its current cell.
        occupied_body = (
            list(self.snake.body)
            if eating
            else list(self.snake.body)[:-1]
        )

        return position in occupied_body

    def step(self, action=None):
        """
        Advance the simulation by one grid movement.

        action: Optional direction tuple, e.g. UP or LEFT.

        Returns:
            state: Current game state
            done: Whether the episode has ended
        """

        if self.game_over:
            return self.get_state(), True

        if action is not None:
            self.snake.change_direction(action)

        # Determine the next head position.
        next_head = (
            self.snake.head[0] + self.snake.next_direction[0],
            self.snake.head[1] + self.snake.next_direction[1],
        )

        # Check whether food will be eaten.
        eating = next_head == self.food.position

        # Check collisions before moving.
        if self.is_wall_collision(next_head):
            self.game_over = True
            return self.get_state(), True

        if self.is_self_collision(next_head, eating):
            self.game_over = True
            return self.get_state(), True

        # Move the snake.
        self.snake.move(grow=eating)

        # Handle food consumption.
        if eating:
            self.score += 10
            self.food.spawn(self.snake.body)

            # The entire grid has been filled.
            if self.food.position is None:
                self.game_over = True
                self.won = True

        return self.get_state(), self.game_over

    def get_state(self):
        """
        Return a snapshot of the environment.

        Suitable for future RL observations and debugging.
        """

        return {
            "snake": list(self.snake.body),
            "head": self.snake.head,
            "direction": self.snake.direction,
            "food": self.food.position,
            "score": self.score,
            "game_over": self.game_over,
            "won": self.won,
        }
