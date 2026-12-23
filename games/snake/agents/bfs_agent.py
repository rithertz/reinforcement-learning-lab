
from collections import deque

from ..settings import (
    GRID_WIDTH,
    GRID_HEIGHT,
    UP,
    RIGHT,
    DOWN,
    LEFT,
)


class BFSAgent:

    def __init__(self):
        self.directions = [UP, RIGHT, DOWN, LEFT]

    def get_neighbors(self, position):
        """Return all valid neighbouring grid positions."""

        x, y = position
        neighbors = []

        for dx, dy in self.directions:
            new_x = x + dx
            new_y = y + dy

            if 0 <= new_x < GRID_WIDTH and 0 <= new_y < GRID_HEIGHT:
                neighbors.append((new_x, new_y))

        return neighbors

    def find_path(self, start, goal, obstacles=None):
        """
        Find the shortest path from start to goal using BFS.

        Returns a list of positions from start to goal,
        or None if no path exists.
        """

        if obstacles is None:
            obstacles = set()
        else:
            obstacles = set(obstacles)

        queue = deque([start])
        visited = {start}
        parent = {start: None}

        while queue:
            current = queue.popleft()

            if current == goal:
                break

            for neighbor in self.get_neighbors(current):

                if neighbor in visited:
                    continue

                if neighbor in obstacles:
                    continue

                visited.add(neighbor)
                parent[neighbor] = current
                queue.append(neighbor)

        if goal not in visited:
            return None

        path = []
        current = goal

        while current is not None:
            path.append(current)
            current = parent[current]

        path.reverse()

        return path

    def get_action(self, state):
        """Choose an action using the combined food and survival policy."""

        action = self.get_combined_action(state)

        if action is None:
            print("No safe movement available.")

        return action

    def find_tail_path(self, state):
        """Find a path from the snake's head to its tail."""

        snake = state["snake"]

        head = snake[0]
        tail = snake[-1]

        obstacles = set(snake[1:-1])

        return self.find_path(
            start=head,
            goal=tail,
            obstacles=obstacles
        )

    def simulate_move(self, snake_body, direction, food_position):
        """Simulate one snake movement without changing the actual game."""

        head = snake_body[0]

        new_head = (
            head[0] + direction[0],
            head[1] + direction[1]
        )

        eating = new_head == food_position

        if not (
            0 <= new_head[0] < GRID_WIDTH
            and 0 <= new_head[1] < GRID_HEIGHT
        ):
            return None

        occupied_body = snake_body if eating else snake_body[:-1]

        if new_head in occupied_body:
            return None

        if eating:
            new_body = (new_head,) + snake_body
        else:
            new_body = (new_head,) + snake_body[:-1]

        return new_body

    def find_time_aware_path(
        self,
        snake_body,
        food_position,
        max_expansions=5000
    ):
        """
        Find a path to food while simulating the snake's body.
        Uses parent pointers to avoid repeatedly copying paths.
        """

        initial_body = tuple(snake_body)

        queue = deque([initial_body])
        visited = {initial_body}
        parent = {initial_body: None}

        expansions = 0

        while queue:

            current_body = queue.popleft()
            expansions += 1

            if expansions > max_expansions:
                print(
                    f"Search budget exhausted: {expansions} "
                    "configurations explored."
                )
                return None

            current_head = current_body[0]

            if current_head == food_position:

                path = []
                body = current_body

                while body != initial_body:
                    path.append(body[0])
                    body = parent[body]

                path.reverse()
                return path

            for direction in self.directions:

                new_body = self.simulate_move(
                    snake_body=current_body,
                    direction=direction,
                    food_position=food_position
                )

                if new_body is None:
                    continue

                if new_body in visited:
                    continue

                visited.add(new_body)
                parent[new_body] = current_body
                queue.append(new_body)

        print(
            f"Search completed: {expansions} configurations explored. "
            "No path exists."
        )

        return None

    def calculate_free_space(self, snake_body, position):
        """
        Count the number of cells reachable from a position,
        treating the current snake body as obstacles.
        """

        obstacles = set(snake_body[1:])

        queue = deque([position])
        visited = {position}

        while queue:

            current = queue.popleft()

            for neighbor in self.get_neighbors(current):

                if neighbor in visited:
                    continue

                if neighbor in obstacles:
                    continue

                visited.add(neighbor)
                queue.append(neighbor)

        return len(visited)

    def evaluate_moves(self, snake_body, food_position):
        """
        Evaluate every legal movement by the free space
        available after that movement.
        """

        evaluations = []

        for direction in self.directions:

            new_body = self.simulate_move(
                snake_body=snake_body,
                direction=direction,
                food_position=food_position
            )

            if new_body is None:
                continue

            new_head = new_body[0]

            free_space = self.calculate_free_space(
                snake_body=new_body,
                position=new_head
            )

            evaluations.append({
                "direction": direction,
                "free_space": free_space,
                "new_head": new_head
            })

        return evaluations

    def get_safe_food_action(self, state):
        """
        Find a food-directed movement that leaves enough
        reachable space for the snake.
        """

        snake_body = tuple(state["snake"])
        start = snake_body[0]
        food_position = state["food"]

        obstacles = set(snake_body[1:-1])

        path = self.find_path(
            start=start,
            goal=food_position,
            obstacles=obstacles
        )

        if path is None or len(path) < 2:
            return None

        next_position = path[1]

        direction = (
            next_position[0] - start[0],
            next_position[1] - start[1]
        )

        new_body = self.simulate_move(
            snake_body=snake_body,
            direction=direction,
            food_position=food_position
        )

        if new_body is None:
            return None

        free_space = self.calculate_free_space(
            snake_body=new_body,
            position=new_body[0]
        )

        if free_space < len(new_body):
            return None

        return direction

    def get_best_survival_action(self, state):
        """
        Select the legal movement that leaves the largest
        reachable area.
        """

        snake_body = tuple(state["snake"])
        food_position = state["food"]

        evaluations = self.evaluate_moves(
            snake_body=snake_body,
            food_position=food_position
        )

        if not evaluations:
            return None

        best_move = max(
            evaluations,
            key=lambda result: result["free_space"]
        )

        return best_move["direction"]

    def get_combined_action(self, state):
        """
        Prioritize food when the first move is safe.
        Otherwise, maximize reachable free space.
        """

        food_action = self.get_safe_food_action(state)

        if food_action is not None:
            return food_action

        return self.get_best_survival_action(state)
