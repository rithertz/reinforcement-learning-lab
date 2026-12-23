from games.snake.game import SnakeGame
from games.snake.agents.bfs_agent import BFSAgent


# Initialize game and agent
game = SnakeGame()
agent = BFSAgent()

# Get the current game state
state = game.get_state()

# Extract positions
start = state["head"]
goal = state["food"]
obstacles = set(state["snake"][1:-1])


# 1. Test BFS pathfinding to food
print("========== FOOD PATHFINDING ==========")

path = agent.find_path(
    start=start,
    goal=goal,
    obstacles=obstacles
)

print("Snake head:", start)
print("Food:", goal)
print("Snake body:", state["snake"])
print("Food path:", path)

if path and len(path) >= 2:
    print("First move:", path[1])
    print("Number of moves:", len(path) - 1)
else:
    print("No path to food found.")


# 2. Test action generation
print("\n========== ACTION GENERATION ==========")

action = agent.get_action(state)

print("BFS action:", action)


# 3. Test pathfinding to tail
print("\n========== TAIL PATHFINDING ==========")

tail_path = agent.find_tail_path(state)

print("Snake head:", state["head"])
print("Snake tail:", state["snake"][-1])
print("Tail path:", tail_path)

if tail_path and len(tail_path) >= 2:
    print("First move towards tail:", tail_path[1])
    print("Number of moves:", len(tail_path) - 1)
else:
    print("No path to tail found.")

print("\n========== MOVEMENT SIMULATION ==========")

snake = (
    (5, 5),
    (4, 5),
    (3, 5),
    (2, 5)
)

# Test normal movement to the right
normal_move = agent.simulate_move(
    snake_body=snake,
    direction=(1, 0),
    food_position=(10, 10)
)

print("Original body:", snake)
print("After normal movement:", normal_move)

# Test eating
eating_move = agent.simulate_move(
    snake_body=snake,
    direction=(1, 0),
    food_position=(6, 5)
)

print("After eating:", eating_move)

print("\n========== TIME-AWARE BFS ==========")

time_aware_path = agent.find_time_aware_path(
    snake_body=tuple(state["snake"]),
    food_position=state["food"]
)

print("Snake head:", state["head"])
print("Food:", state["food"])
print("Time-aware path:", time_aware_path)

if time_aware_path is not None:
    print("Number of moves:", len(time_aware_path))
else:
    print("No safe path found.")

print("\n========== FLOOD FILL ==========")

free_space = agent.calculate_free_space(
    snake_body=tuple(state["snake"]),
    position=state["head"]
)

print("Snake length:", len(state["snake"]))
print("Reachable free cells:", free_space)

print("\n========== MOVE EVALUATION ==========")

evaluations = agent.evaluate_moves(
    snake_body=tuple(state["snake"]),
    food_position=state["food"]
)

for result in evaluations:
    print(
        f"Direction: {result['direction']} | "
        f"Free space: {result['free_space']} | "
        f"New head: {result['new_head']}"
    )

print("\n========== SAFE FOOD ACTION ==========")

safe_action = agent.get_safe_food_action(state)

print("Safe food action:", safe_action)

print("\n========== BEST SURVIVAL ACTION ==========")

best_action = agent.get_best_survival_action(state)

print("Best survival action:", best_action)

print("\n========== COMBINED POLICY ==========")

combined_action = agent.get_combined_action(state)

print("Combined action:", combined_action)