from games.snake.agents.rewards import SnakeRewards

rewards = SnakeRewards()

# Scenario 1: Snake moves closer to food
old_state = {
    "head": (10, 10),
    "food": (15, 10),
    "score": 0
}

new_state = {
    "head": (11, 10),
    "food": (15, 10),
    "score": 0
}

print("Closer:", rewards.calculate_reward(
    old_state, new_state, False
))


# Scenario 2: Snake moves farther from food
old_state = {
    "head": (10, 10),
    "food": (15, 10),
    "score": 0
}

new_state = {
    "head": (9, 10),
    "food": (15, 10),
    "score": 0
}

print("Farther:", rewards.calculate_reward(
    old_state, new_state, False
))


# Scenario 3: Snake eats food
old_state = {
    "head": (14, 10),
    "food": (15, 10),
    "score": 0
}

new_state = {
    "head": (15, 10),
    "food": (20, 20),
    "score": 10
}

print("Food:", rewards.calculate_reward(
    old_state, new_state, False
))


# Scenario 4: Snake dies
print("Death:", rewards.calculate_reward(
    old_state, new_state, True
))