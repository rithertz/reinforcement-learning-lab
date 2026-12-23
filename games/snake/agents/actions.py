class SnakeActions:

    LEFT = 0
    STRAIGHT = 1
    RIGHT = 2

    def get_direction(self, action, current_direction):

        dx, dy = current_direction

        if action == self.STRAIGHT:
            return current_direction

        elif action == self.LEFT:
            return (dy, -dx)

        elif action == self.RIGHT:
            return (-dy, dx)

        else:
            raise ValueError(f"Invalid action: {action}")