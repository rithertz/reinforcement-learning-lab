from games.snake.agents.q_learning import QLearning

agent = QLearning()

state_a = [0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0]
state_b = [1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0]

print("State A:", agent.get_q_values(state_a))
print("State B:", agent.get_q_values(state_b))

# Modify one Q-value
agent.get_q_values(state_a)[1] = 2.5

print("\nAfter updating State A:")
print("State A:", agent.get_q_values(state_a))
print("State B:", agent.get_q_values(state_b))

print("\nNumber of states:", len(agent.q_table))