import csv

from pathlib import Path
from .agents.trainer import QLearningTrainer

def save_history(history):
    project_root = Path(__file__).resolve().parents[2]
    log_directory = project_root / "logs"
    log_directory.mkdir(parents=True, exist_ok=True)

    log_file = log_directory / "snake_training.csv"

    fieldnames = [
        "episode",
        "reward",
        "score",
        "steps",
        "epsilon",
        "done"
    ]

    with log_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for episode, result in enumerate(history, start=1):
            writer.writerow({
                "episode": episode,
                **result
            })

    print(f"Training history saved to: {log_file}")

def run_training(episodes=500, report_every=50, max_steps=1000):
    trainer = QLearningTrainer(max_steps=max_steps)

    history = []

    print("Starting Snake Q-learning training...")
    print(f"Episodes: {episodes}")
    print(f"Maximum steps per episode: {max_steps}")
    print("-" * 55)

    for episode in range(1, episodes + 1):
        result = trainer.train_episode()
        history.append(result)

        if episode % report_every == 0 or episode == 1:
            recent_results = history[-report_every:]

            average_score = sum(
                item["score"] for item in recent_results
            ) / len(recent_results)

            average_reward = sum(
                item["reward"] for item in recent_results
            ) / len(recent_results)

            print(
                f"Episode: {episode:4d} | "
                f"Avg Score: {average_score:7.2f} | "
                f"Avg Reward: {average_reward:8.2f} | "
                f"Epsilon: {result['epsilon']:.4f}"
            )

    print("-" * 55)
    print("Training completed.")

    save_history(history)
    model_path = (Path(__file__).resolve().parents[2]/ "models"/ "snake_q_table.json")

    trainer.agent.save(model_path)
    return trainer, history


def main():
    run_training()


if __name__ == "__main__":
    main()
