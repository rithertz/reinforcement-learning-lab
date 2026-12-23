from ..settings import (GRID_WIDTH, GRID_HEIGHT, UP, RIGHT, DOWN, LEFT, )

class SnakeStateEncoder:
    def __init__(self):
        pass

    def get_relative_directions(self, direction):
        if direction == UP:
            return LEFT, UP, RIGHT

        elif direction == RIGHT:
            return UP, RIGHT, DOWN

        elif direction == DOWN:
            return RIGHT, DOWN, LEFT

        elif direction == LEFT:
            return DOWN, LEFT, UP

    def is_danger(self, position, snake_body, food_position):

        x, y = position

        # Check wall collision
        if (
            x < 0 or x >= GRID_WIDTH
            or y < 0 or y >= GRID_HEIGHT
        ):
            return True

        # If eating, the tail will NOT move.
        # Otherwise, the tail moves away.
        if position == food_position:
            occupied_body = snake_body
        else:
            occupied_body = snake_body[:-1]

        # Check collision with snake body
        if position in occupied_body:
            return True

        return False

    def get_danger_features(self, snake_body, direction, food_position):

        head = snake_body[0]

        left, straight, right = self.get_relative_directions(direction)

        left_position = (
            head[0] + left[0],
            head[1] + left[1]
        )

        straight_position = (
            head[0] + straight[0],
            head[1] + straight[1]
        )

        right_position = (
            head[0] + right[0],
            head[1] + right[1]
        )

        danger_straight = self.is_danger(
            straight_position, snake_body, food_position
        )

        danger_right = self.is_danger(
            right_position, snake_body, food_position
        )

        danger_left = self.is_danger(
            left_position, snake_body, food_position
        )

        return [
            int(danger_straight),
            int(danger_right),
            int(danger_left)
        ]

    def get_direction_features(self, direction):

        return [
            int(direction == UP),
            int(direction == DOWN),
            int(direction == LEFT),
            int(direction == RIGHT)
        ]

    def get_food_features(self, head, food):

        return [
            int(food[0] < head[0]),  # Food left
            int(food[0] > head[0]),  # Food right
            int(food[1] < head[1]),  # Food up
            int(food[1] > head[1])   # Food down
        ]

    def encode(self, state):

        snake_body = state["snake"]
        head = state["head"]
        direction = state["direction"]
        food = state["food"]

        danger = self.get_danger_features(
            snake_body, direction, food
        )

        direction_features = self.get_direction_features(
            direction
        )

        food_features = self.get_food_features(
            head, food
        )

        return danger + direction_features + food_features