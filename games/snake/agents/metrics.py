
from statistics import mean


def calculate_training_metrics(history, training_duration=0.0):
    """Calculate summary metrics from completed training episodes."""

    if not history:
        raise ValueError("Training history cannot be empty.")

    scores = [item["score"] for item in history]
    rewards = [item["reward"] for item in history]
    steps = [item["steps"] for item in history]
    epsilons = [item["epsilon"] for item in history]

    recent_scores = scores[-50:]
    recent_rewards = rewards[-50:]

    return {
        "episodes_completed": len(history),
        "average_score": mean(scores),
        "best_score": max(scores),
        "average_reward": mean(rewards),
        "average_steps": mean(steps),
        "final_epsilon": epsilons[-1],
        "average_score_last_50": mean(recent_scores),
        "average_reward_last_50": mean(recent_rewards),
        "unique_states": None,
        "training_duration_seconds": training_duration,
    }
