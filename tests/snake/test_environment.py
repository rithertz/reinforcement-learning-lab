from games.snake.agents.environment import SnakeEnvironment

env = SnakeEnvironment()

observation = env.reset()

print("Initial observation:", observation)

for i in range(10):

    action = 1  # Continue straight

    next_observation, reward, done = env.step(action)

    print(f"\nStep {i + 1}")
    print("Observation:", next_observation)
    print("Reward:", reward)
    print("Done:", done)

    if done:
        break