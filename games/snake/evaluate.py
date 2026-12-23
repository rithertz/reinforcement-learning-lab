
from pathlib import Path

from .agents.environment import SnakeEnvironment
from .agents.q_learning import QLearning


def find_latest_model(models_directory: Path) -> Path:
    """Find the most recently modified trained Q-table."""

    model_files = list(models_directory.glob("snake_run_*.json"))

    if not model_files:
        raise FileNotFoundError(
            f"No trained models found in: {models_directory}\n"
            "Run the training application first."
        )

    return max(model_files, key=lambda path: path.stat().st_mtime)


def evaluate_agent(
    episodes: int = 100,
    max_steps: int = 1000,
    model_path: str | Path | None = None,
):
    """Evaluate a trained Snake agent without exploration."""

    if episodes <= 0:
        raise ValueError("Episodes must be greater than zero.")

    if max_steps <= 0:
        raise ValueError("Maximum steps must be greater than zero.")

    project_root = Path(__file__).resolve().parents[2]
    models_directory = project_root / "models"

    # Use an explicitly supplied model, or automatically find the latest.
    if model_path is None:
        selected_model = find_latest_model(models_directory)
    else:
        selected_model = Path(model_path)

        if not selected_model.is_absolute():
            selected_model = project_root / selected_model

    if not selected_model.exists():
        raise FileNotFoundError(
            f"Trained model not found: {selected_model}"
        )

    agent = QLearning()
    agent.load(selected_model)

    scores = []
    total_steps = 0
    completed_episodes = 0
    wins = 0

    print("\nStarting Snake agent evaluation...")
    print(f"Model: {selected_model.name}")
    print(f"Episodes: {episodes}")
    print(f"Maximum steps per episode: {max_steps}")
    print("Exploration: Disabled (epsilon = 0.0)")
    print("-" * 60)

    for episode in range(1, episodes + 1):
        env = SnakeEnvironment()
        state = env.reset()

        steps = 0

        for _ in range(max_steps):
            # Greedy action selection: choose the best learned action.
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

    print("-" * 60)
    print("Evaluation completed.")
    print(f"Model evaluated: {selected_model.name}")
    print(f"Average score: {sum(scores) / episodes:.2f}")
    print(f"Best score: {max(scores)}")
    print(f"Average steps: {total_steps / episodes:.2f}")
    print(f"Completed episodes: {completed_episodes}/{episodes}")
    print(f"Board completion wins: {wins}/{episodes}")

    return scores


def main():
    evaluate_agent()


if __name__ == "__main__":
    main()
