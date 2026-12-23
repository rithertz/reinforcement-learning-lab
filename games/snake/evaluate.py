
import csv
import json
from datetime import datetime
from pathlib import Path
from statistics import mean, median, pstdev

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


def save_evaluation_results(
    project_root: Path,
    model_name: str,
    run_id: str,
    episode_results: list[dict],
    metrics: dict,
) -> tuple[Path, Path]:
    """Save individual evaluation results and aggregate metrics."""

    logs_directory = project_root / "logs"
    results_directory = project_root / "results"

    logs_directory.mkdir(parents=True, exist_ok=True)
    results_directory.mkdir(parents=True, exist_ok=True)

    csv_path = logs_directory / f"evaluation_{run_id}.csv"
    json_path = results_directory / f"evaluation_{run_id}_summary.json"

    # Save individual episode results.
    fieldnames = [
        "episode",
        "score",
        "steps",
        "terminated",
        "reached_step_limit",
        "board_won",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(episode_results)

    # Save aggregate evaluation metrics.
    summary = {
        "evaluation_run_id": run_id,
        "model_evaluated": model_name,
        "metrics": metrics,
        "score_distribution": {
            str(score): count
            for score, count in sorted(
                _score_distribution(
                    [result["score"] for result in episode_results]
                ).items()
            )
        },
    }

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    return csv_path, json_path


def _score_distribution(scores: list[int]) -> dict[int, int]:
    """Count how frequently each score occurred."""

    distribution = {}

    for score in scores:
        distribution[score] = distribution.get(score, 0) + 1

    return distribution


def evaluate_agent(
    episodes: int = 500,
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

    # Select an explicitly supplied model or the latest model.
    if model_path is None:
        selected_model = find_latest_model(models_directory)
    else:
        selected_model = Path(model_path)

        if not selected_model.is_absolute():
            selected_model = project_root / selected_model

    if not selected_model.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {selected_model}"
        )

    agent = QLearning()
    agent.load(selected_model)

    scores = []
    episode_results = []

    total_steps = 0
    completed_episodes = 0
    step_limit_episodes = 0
    wins = 0

    print("\nStarting Snake agent evaluation...")
    print(f"Model: {selected_model.name}")
    print(f"Episodes: {episodes}")
    print(f"Maximum steps per episode: {max_steps}")
    print("Exploration: Disabled (epsilon = 0.0)")
    print("-" * 65)

    for episode in range(1, episodes + 1):
        env = SnakeEnvironment()
        state = env.reset()

        steps = 0
        terminated = False

        for _ in range(max_steps):
            # Greedy action selection: use the learned Q-values.
            action = agent.choose_action(state, epsilon=0.0)

            next_state, reward, done = env.step(action)

            state = next_state
            steps += 1

            if done:
                terminated = True
                completed_episodes += 1
                break

        reached_step_limit = not terminated

        if reached_step_limit:
            step_limit_episodes += 1

        score = env.game.score
        board_won = env.game.won

        scores.append(score)
        total_steps += steps

        if board_won:
            wins += 1

        episode_results.append({
            "episode": episode,
            "score": score,
            "steps": steps,
            "terminated": terminated,
            "reached_step_limit": reached_step_limit,
            "board_won": board_won,
        })

        if episode % 10 == 0 or episode == 1:
            recent_scores = scores[-10:]
            average_score = mean(recent_scores)

            print(
                f"Episode: {episode:3d} | "
                f"Score: {score:4d} | "
                f"Avg Score (last 10): {average_score:7.2f} | "
                f"Steps: {steps:4d}"
            )

    # Calculate aggregate evaluation metrics.
    metrics = {
        "episodes_evaluated": episodes,
        "average_score": mean(scores),
        "median_score": median(scores),
        "best_score": max(scores),
        "worst_score": min(scores),
        "score_standard_deviation": pstdev(scores),
        "average_steps": total_steps / episodes,
        "completed_episodes": completed_episodes,
        "step_limit_episodes": step_limit_episodes,
        "board_completion_wins": wins,
        "board_completion_rate": wins / episodes,
        "step_limit_rate": step_limit_episodes / episodes,
    }

    # Generate a unique ID for this evaluation.
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    csv_path, json_path = save_evaluation_results(
        project_root=project_root,
        model_name=selected_model.name,
        run_id=run_id,
        episode_results=episode_results,
        metrics=metrics,
    )

    # Display final results.
    print("-" * 65)
    print("EVALUATION COMPLETED")
    print("-" * 65)
    print(f"Model evaluated: {selected_model.name}")
    print(f"Episodes evaluated: {episodes}")
    print(f"Average score: {metrics['average_score']:.2f}")
    print(f"Median score: {metrics['median_score']:.2f}")
    print(f"Best score: {metrics['best_score']}")
    print(f"Worst score: {metrics['worst_score']}")
    print(
        "Score standard deviation: "
        f"{metrics['score_standard_deviation']:.2f}"
    )
    print(f"Average steps: {metrics['average_steps']:.2f}")
    print(
        f"Completed episodes: "
        f"{completed_episodes}/{episodes}"
    )
    print(
        f"Reached step limit: "
        f"{step_limit_episodes}/{episodes}"
    )
    print(f"Board completion wins: {wins}/{episodes}")
    print("-" * 65)
    print(f"Evaluation CSV: {csv_path}")
    print(f"Evaluation summary: {json_path}")

    return scores


def main():
    evaluate_agent(episodes=500)


if __name__ == "__main__":
    main()
