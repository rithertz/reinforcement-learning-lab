
import csv
from datetime import datetime
from pathlib import Path
import json
import time

from .agents.metrics import calculate_training_metrics
import pygame as pg
from .agents.config import SnakeTrainingConfig
from .renderer import SnakeRenderer
from .agents.trainer import QLearningTrainer
from .agents.checkpoint import CheckpointManager
from .settings import (
    WINDOW_WIDTH,
    WINDOW_HEIGHT,
    RENDER_FPS,
    BACKGROUND_COLOR,
    TEXT_COLOR,
)


# --------------------------------------------------
# Window layout
# --------------------------------------------------

GAME_WIDTH = WINDOW_WIDTH
GAME_HEIGHT = WINDOW_HEIGHT

WINDOW_WIDTH_TOTAL = 1400
WINDOW_HEIGHT_TOTAL = 720

SIDE_PANEL_WIDTH = 260

GAME_X = 300
GAME_Y = 60

LEFT_X = 20
RIGHT_X = 1120

PANEL_TOP = 30


class SnakeTrainingApplication:

    def __init__(self, episodes=500, resume_checkpoint=None):
        pg.init()

        self.screen = pg.display.set_mode(
            (WINDOW_WIDTH_TOTAL, WINDOW_HEIGHT_TOTAL)
        )

        pg.display.set_caption(
            "RL Lab - Snake Q-Learning Training"
        )

        self.clock = pg.time.Clock()

        # Original game rendering surface.
        self.game_surface = pg.Surface(
            (GAME_WIDTH, GAME_HEIGHT)
        )

        self.renderer = SnakeRenderer(self.game_surface)


        # Centralized training configuration.
        self.config = SnakeTrainingConfig(
            episodes=episodes,
        )

        self.config.validate()

        # RL trainer uses the centralized configuration.
        self.trainer = QLearningTrainer(
            config=self.config,
        )

        self.total_episodes = self.config.episodes
        self.history = []
        self.training_start_time = time.time()

        project_root = Path(__file__).resolve().parents[2]
        self.checkpoint_directory = project_root / "checkpoints"
        self.checkpoint_directory.mkdir(parents=True, exist_ok=True)

        if resume_checkpoint is not None:
            self.checkpoint_manager = CheckpointManager(resume_checkpoint)
            checkpoint_data = self.checkpoint_manager.load(self.trainer)

            self.config = self.trainer.config
            self.total_episodes = self.config.episodes

            self.history = checkpoint_data["history"]
            self.current_episode = checkpoint_data["completed_episodes"] + 1
            self.run_id = checkpoint_data.get("run_id")

            if not self.run_id:
                checkpoint_name = Path(resume_checkpoint).name
                self.run_id = checkpoint_name.removeprefix("snake_run_").removesuffix("_checkpoint.json")

            print(
                f"Resuming {self.run_id} from episode "
                f"{self.current_episode}"
            )
        else:
            self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.current_episode = 1
            self.checkpoint_manager = CheckpointManager(
                self.checkpoint_directory
                / f"snake_run_{self.run_id}_checkpoint.json"
            )
            print(f"Starting new experiment: {self.run_id}")

        self.run_name = f"snake_run_{self.run_id}"

        self.running = True
        self.paused = False
        self.training_complete = self.current_episode > self.total_episodes

        # Speed modes: 5 steps/sec, 30 steps/sec, or maximum throughput.
        self.speed_modes = [
            ("SLOW", 5),
            ("MEDIUM", 30),
            ("FAST", None),
        ]

        self.speed_mode_index = 0
        self.accumulator = 0.0

        self.font = pg.font.Font(None, 27)
        self.small_font = pg.font.Font(None, 21)
        self.title_font = pg.font.Font(None, 31)

        if self.training_complete:
            self.paused = True
            print("This checkpoint has already reached the target episode count.")
        else:
            # Resume at a fresh episode boundary. Any Q updates made during
            # an interrupted episode are retained in the checkpoint.
            self.trainer.start_episode()

    # --------------------------------------------------
    # Events
    # --------------------------------------------------

    def handle_events(self):

        for event in pg.event.get():

            if event.type == pg.QUIT:
                self.running = False

            elif event.type == pg.KEYDOWN:

                if event.key == pg.K_ESCAPE:
                    self.running = False

                elif event.key == pg.K_SPACE:
                    if not self.training_complete:
                        self.paused = not self.paused

                elif event.key == pg.K_f:
                    self.speed_mode_index = (
                        self.speed_mode_index + 1
                    ) % len(self.speed_modes)

                    self.accumulator = 0.0

    # --------------------------------------------------
    # Training
    # --------------------------------------------------

    def finish_episode(self, result):

        self.history.append({
            "reward": result["total_reward"],
            "score": result["score"],
            "steps": result["steps"],
            "epsilon": result["epsilon"],
            "done": result["done"],
        })

        completed_episodes = len(self.history)

        # Save every 10 completed episodes.
        if completed_episodes % 10 == 0:
            self.save_checkpoint()

        if completed_episodes >= self.total_episodes:

            self.training_complete = True
            self.paused = True

            self.save_checkpoint()
            self.save_results()

            print("Training completed!")
            return

        self.current_episode = completed_episodes + 1
        self.trainer.start_episode()

    def update_training(self):

        if self.paused:
            return

        result = self.trainer.train_step()

        if result["episode_complete"]:
            self.finish_episode(result)

    # --------------------------------------------------
    # Text rendering
    # --------------------------------------------------

    def draw_text(
        self,
        text,
        position,
        font=None,
        color=TEXT_COLOR,
    ):

        if font is None:
            font = self.font

        surface = font.render(
            str(text),
            True,
            color,
        )

        self.screen.blit(surface, position)

    def draw_panel(self, rect):

        pg.draw.rect(
            self.screen,
            (28, 28, 35),
            rect,
            border_radius=8,
        )

    # --------------------------------------------------
    # Left panel: Training statistics
    # --------------------------------------------------

    def draw_left_panel(self):

        panel_rect = (
            LEFT_X,
            PANEL_TOP,
            SIDE_PANEL_WIDTH,
            660,
        )

        self.draw_panel(panel_rect)

        x = LEFT_X + 15
        y = PANEL_TOP + 18

        self.draw_text(
            "TRAINING STATUS",
            (x, y),
            self.title_font,
        )

        y += 52

        recent = self.history[-50:]

        average_score = (
            sum(item["score"] for item in recent) / len(recent)
            if recent else 0
        )

        average_reward = (
            sum(item["reward"] for item in recent) / len(recent)
            if recent else 0
        )

        best_score = max(
            (item["score"] for item in self.history),
            default=0,
        )

        metrics = [
            ("Episode", f"{self.current_episode}/{self.total_episodes}"),
            ("Current score", self.trainer.env.game.score),
            ("Best score", best_score),
            ("Avg score (50)", f"{average_score:.1f}"),
            ("Avg reward (50)", f"{average_reward:.2f}"),
            ("Epsilon", f"{self.trainer.epsilon:.4f}"),
            ("Steps", self.trainer.steps),
            ("States learned", len(self.trainer.agent.q_table)),
        ]

        # Compact label/value rows.
        for label, value in metrics:

            self.draw_text(
                label,
                (x, y),
                self.small_font,
                (165, 165, 175),
            )

            value_surface = self.small_font.render(
                str(value),
                True,
                TEXT_COLOR,
            )

            value_x = (
                LEFT_X + SIDE_PANEL_WIDTH - 15
                - value_surface.get_width()
            )

            self.screen.blit(
                value_surface,
                (value_x, y),
            )

            y += 29

        # Divider.
        y += 4

        pg.draw.line(
            self.screen,
            (75, 75, 85),
            (x, y),
            (x + SIDE_PANEL_WIDTH - 30, y),
        )

        y += 13

        self.draw_text(
            "SIMULATION",
            (x, y),
            self.small_font,
            (165, 165, 175),
        )

        y += 26

        speed_name, steps_per_second = self.speed_modes[
            self.speed_mode_index
        ]

        if steps_per_second is None:
            speed_text = "FAST - MAX SPEED"
        else:
            speed_text = (
                f"{speed_name} - {steps_per_second} steps/sec"
            )

        status_text = (
            "COMPLETE"
            if self.training_complete
            else "PAUSED" if self.paused else "RUNNING"
        )

        self.draw_text(
            speed_text,
            (x, y),
            self.small_font,
        )

        y += 25

        self.draw_text(
            status_text,
            (x, y),
            self.small_font,
            (100, 220, 130)
            if not self.paused else (240, 190, 80),
        )

        # Divider.
        y += 15

        pg.draw.line(
            self.screen,
            (75, 75, 85),
            (x, y),
            (x + SIDE_PANEL_WIDTH - 30, y),
        )

        y += 12

        self.draw_text(
            "CONTROLS",
            (x, y),
            self.small_font,
            (165, 165, 175),
        )

        y += 23

        controls = [
            "SPACE - Pause / Resume",
            "F - Cycle speed modes",
            "ESC - Quit",
        ]

        for control in controls:

            self.draw_text(
                control,
                (x, y),
                self.small_font,
            )

            y += 23

    # --------------------------------------------------
    # Right panel: Graphs
    # --------------------------------------------------

    def draw_graph(
        self,
        title,
        values,
        rect,
        max_value=None,
    ):

        x, y, width, height = rect

        pg.draw.rect(
            self.screen,
            (18, 18, 24),
            rect,
            border_radius=7,
        )

        self.draw_text(
            title,
            (x + 10, y + 10),
            self.small_font,
        )

        left = x + 30
        right = x + width - 12
        top = y + 45
        bottom = y + height - 20

        graph_width = right - left
        graph_height = bottom - top

        # Graph axes.
        pg.draw.line(
            self.screen,
            (100, 100, 110),
            (left, top),
            (left, bottom),
        )

        pg.draw.line(
            self.screen,
            (100, 100, 110),
            (left, bottom),
            (right, bottom),
        )

        if not values:
            return

        visible_values = values[-100:]

        minimum = min(visible_values)

        if max_value is None:
            maximum = max(visible_values)
        else:
            maximum = max_value

        if maximum <= minimum:
            maximum = minimum + 1

        points = []

        for index, value in enumerate(visible_values):

            point_x = left + (
                index / max(len(visible_values) - 1, 1)
            ) * graph_width

            normalized = (
                (value - minimum) / (maximum - minimum)
            )

            point_y = bottom - normalized * graph_height

            points.append((
                int(point_x),
                int(point_y),
            ))

        if len(points) >= 2:

            pg.draw.lines(
                self.screen,
                (80, 220, 130),
                False,
                points,
                2,
            )

    def draw_right_panel(self):

        panel_rect = (
            RIGHT_X,
            PANEL_TOP,
            SIDE_PANEL_WIDTH,
            660,
        )

        self.draw_panel(panel_rect)

        x = RIGHT_X + 10

        self.draw_text(
            "LEARNING PROGRESS",
            (x, PANEL_TOP + 15),
            self.title_font,
        )

        scores = [
            item["score"]
            for item in self.history
        ]

        epsilons = [
            item["epsilon"]
            for item in self.history
        ]

        rewards = [
            item["reward"]
            for item in self.history
        ]

        average_scores = []

        for index in range(len(scores)):

            window = scores[max(0, index - 49):index + 1]

            average_scores.append(
                sum(window) / len(window)
            )

        graph_width = SIDE_PANEL_WIDTH - 16
        graph_height = 165
        graph_x = RIGHT_X + 8

        self.draw_graph(
            "Average score (50 episodes)",
            average_scores,
            (
                graph_x,
                PANEL_TOP + 60,
                graph_width,
                graph_height,
            ),
        )

        self.draw_graph(
            "Episode reward",
            rewards,
            (
                graph_x,
                PANEL_TOP + 240,
                graph_width,
                graph_height,
            ),
        )

        self.draw_graph(
            "Epsilon decay",
            epsilons,
            (
                graph_x,
                PANEL_TOP + 420,
                graph_width,
                graph_height,
            ),
            max_value=1.0,
        )

    # --------------------------------------------------
    # Game rendering
    # --------------------------------------------------

    def draw_game(self):

        state = self.trainer.env.game.get_state()

        self.game_surface.fill(BACKGROUND_COLOR)

        self.renderer.draw_grid()
        self.renderer.draw_snake(state["snake"])
        self.renderer.draw_food(state["food"])

        # Original game dimensions: 800 x 600.
        self.screen.blit(
            self.game_surface,
            (GAME_X, GAME_Y),
        )

        pg.draw.rect(
            self.screen,
            (75, 75, 85),
            (
                GAME_X - 2,
                GAME_Y - 2,
                GAME_WIDTH + 4,
                GAME_HEIGHT + 4,
            ),
            2,
        )

    # --------------------------------------------------
    # Main rendering
    # --------------------------------------------------

    def render(self):

        self.screen.fill((15, 15, 20))

        self.draw_left_panel()
        self.draw_game()
        self.draw_right_panel()

        pg.display.flip()

    # --------------------------------------------------
    # Checkpointing and saving results
    # --------------------------------------------------

    def save_checkpoint(self):
        """Save the latest recoverable training progress."""

        completed_episodes = len(self.history)

        self.checkpoint_manager.save(
            trainer=self.trainer,
            completed_episodes=completed_episodes,
            history=self.history,
            run_id=self.run_id,
        )

        print(
            f"Checkpoint saved: episode "
            f"{completed_episodes}/{self.total_episodes}"
        )

    
    def save_results(self):
        project_root = Path(__file__).resolve().parents[2]

        log_directory = project_root / "logs"
        model_directory = project_root / "models"
        results_directory = project_root / "results"

        log_directory.mkdir(parents=True, exist_ok=True)
        model_directory.mkdir(parents=True, exist_ok=True)
        results_directory.mkdir(parents=True, exist_ok=True)

        log_file = log_directory / f"{self.run_name}.csv"

        # Save episode-by-episode history.
        with log_file.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "episode",
                    "reward",
                    "score",
                    "steps",
                    "epsilon",
                    "done",
                ],
            )

            writer.writeheader()

            for episode, result in enumerate(self.history, start=1):
                writer.writerow({
                    "episode": episode,
                    **result,
                })

        # Save the trained Q-table.
        model_path = model_directory / f"{self.run_name}.json"
        self.trainer.agent.save(model_path)

        # Calculate experiment metrics.
        duration = time.time() - self.training_start_time

        metrics = calculate_training_metrics(
            self.history,
            training_duration=duration,
        )

        metrics["unique_states"] = len(self.trainer.agent.q_table)

        # Save experiment summary.
        summary_path = results_directory / f"{self.run_name}_summary.json"

        summary_data = {
            "run_id": self.run_id,
            "configuration": {
                "episodes": self.config.episodes,
                "max_steps": self.config.max_steps,
                "learning_rate": self.config.learning_rate,
                "discount_factor": self.config.discount_factor,
                "epsilon": self.config.epsilon,
                "epsilon_min": self.config.epsilon_min,
                "epsilon_decay": self.config.epsilon_decay,
                "seed": self.config.seed,
            },
            "metrics": metrics,
        }

        with summary_path.open("w", encoding="utf-8") as file:
            json.dump(summary_data, file, indent=4)

        # Print final summary.
        print("\n" + "=" * 55)
        print("TRAINING EXPERIMENT SUMMARY")
        print("=" * 55)

        for key, value in metrics.items():
            print(f"{key.replace('_', ' ').title():30s}: {value}")

        print("=" * 55)
        print(f"Training history: {log_file}")
        print(f"Q-table:          {model_path}")
        print(f"Experiment summary: {summary_path}")


    # --------------------------------------------------
    # Main application loop
    # --------------------------------------------------

    def run(self):

        try:
            while self.running:

                frame_time = (
                    self.clock.tick(RENDER_FPS) / 1000.0
                )

                self.handle_events()

                if not self.paused:

                    speed_name, steps_per_second = self.speed_modes[
                        self.speed_mode_index
                    ]

                    if steps_per_second is None:

                        # FAST: maximum training throughput.
                        for _ in range(100):
                            self.update_training()

                            if self.paused:
                                break

                    else:

                        # SLOW and MEDIUM: time-based simulation.
                        self.accumulator += (
                            frame_time * steps_per_second
                        )

                        steps_to_run = int(self.accumulator)
                        self.accumulator -= steps_to_run

                        for _ in range(steps_to_run):
                            self.update_training()

                            if self.paused:
                                break

                self.render()

        finally:
            # Keep the latest Q-table and completed-episode history on exit.
            # An interrupted episode's Q updates are preserved, but that
            # episode is restarted when the checkpoint is resumed.
            if not self.training_complete:
                self.save_checkpoint()

            pg.quit()


def main():

    project_root = Path(__file__).resolve().parents[2]
    checkpoint_directory = project_root / "checkpoints"

    checkpoints = sorted(
        checkpoint_directory.glob("snake_run_*_checkpoint.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    ) if checkpoint_directory.exists() else []

    resume_checkpoint = None

    if checkpoints:
        print("\nExisting training checkpoints:")

        for index, checkpoint in enumerate(checkpoints, start=1):
            print(f"{index}. {checkpoint.name}")

        choice = input(
            "\nResume the latest checkpoint? (y/n): "
        ).strip().lower()

        if choice == "y":
            resume_checkpoint = checkpoints[0]

    application = SnakeTrainingApplication(
        episodes=500,
        resume_checkpoint=resume_checkpoint,
    )

    application.run()


if __name__ == "__main__":
    main()
