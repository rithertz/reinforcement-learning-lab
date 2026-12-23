
from pathlib import Path

from .agents.environment import SnakeEnvironment
from .agents.q_learning import QLearning


def evaluate_agent(episodes=100, max_steps=1000):
    project_root = Path(__file__).resolve().parents[2]
    model_path = project_root / "models" / "snake_q_table.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}. "
            "Run the training module first."
        )

    agent = QLearning()
    agent.load(model_path)

    scores = []
    total_steps = 0
    completed_episodes = 0
    wins = 0

    print("Starting Snake agent evaluation...")
    print(f"Episodes: {episodes}")
    print(f"Maximum steps per episode: {max_steps}")
    print("-" * 55)

    for episode in range(1, episodes + 1):
        env = SnakeEnvironment()
        state = env.reset()

        steps = 0

        for _ in range(max_steps):
            # Epsilon = 0 means always choose the best known action.
            action = agent.choose_action(state, epsilon=0.0)

            next_state, reward, done = env.step(action)

            state = next_state
            steps += 1

            if done:
                completed_episodes += 1
                break

        score = env.game.score
        scores.append(score)
        total_steps += steps

        if env.game.won:
            wins += 1

        if episode % 10 == 0 or episode == 1:
            recent_scores = scores[-10:]
            average_score = sum(recent_scores) / len(recent_scores)

            print(
                f"Episode: {episode:3d} | "
                f"Score: {score:4d} | "
                f"Avg Score (last 10): {average_score:7.2f} | "
                f"Steps: {steps:4d}"
            )

    print("-" * 55)
    print("Evaluation completed.")
    print(f"Average score: {sum(scores) / len(scores):.2f}")
    print(f"Best score: {max(scores)}")
    print(f"Average steps: {total_steps / episodes:.2f}")
    print(f"Completed episodes: {completed_episodes}/{episodes}")
    print(f"Board completion wins: {wins}/{episodes}")

    return scores


def main():
    evaluate_agent()


if __name__ == "__main__":
    main()
