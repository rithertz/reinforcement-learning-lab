import pygame as pg

from .agents.bfs_agent import BFSAgent
from .game import SnakeGame
from .settings import (
    RENDER_FPS,
    SIMULATION_DT,
    WINDOW_WIDTH,
    WINDOW_HEIGHT,
    CELL_SIZE,
    BACKGROUND_COLOR,
    SNAKE_COLOR,
    SNAKE_HEAD_COLOR,
    FOOD_COLOR,
    GRID_COLOR,
    TEXT_COLOR,
    UP,
    RIGHT,
    DOWN,
    LEFT,
)


class SnakeRenderer:
    """Responsible for drawing the game."""

    def __init__(self, screen):
        self.screen = screen
        self.font = pg.font.Font(None, 32)
        self.large_font = pg.font.Font(None, 64)

    def draw_grid(self):
        for x in range(0, WINDOW_WIDTH, CELL_SIZE):
            pg.draw.line(
                self.screen,
                GRID_COLOR,
                (x, 0),
                (x, WINDOW_HEIGHT),
            )

        for y in range(0, WINDOW_HEIGHT, CELL_SIZE):
            pg.draw.line(
                self.screen,
                GRID_COLOR,
                (0, y),
                (WINDOW_WIDTH, y),
            )

    def draw_snake(self, snake_body):
        for index, (x, y) in enumerate(snake_body):
            color = SNAKE_HEAD_COLOR if index == 0 else SNAKE_COLOR

            rect = pg.Rect(
                x * CELL_SIZE,
                y * CELL_SIZE,
                CELL_SIZE,
                CELL_SIZE,
            )

            pg.draw.rect(
                self.screen,
                color,
                rect,
                border_radius=4,
            )

    def draw_food(self, food_position):
        if food_position is None:
            return

        x, y = food_position

        center = (
            x * CELL_SIZE + CELL_SIZE // 2,
            y * CELL_SIZE + CELL_SIZE // 2,
        )

        pg.draw.circle(
            self.screen,
            FOOD_COLOR,
            center,
            CELL_SIZE // 2 - 2,
        )

    def draw_hud(self, score, ai_mode, agent_stalled):
        score_text = self.font.render(
            f"Score: {score}",
            True,
            TEXT_COLOR,
        )

        if agent_stalled:
            mode = "AI STALLED"
        else:
            mode = "AI MODE" if ai_mode else "HUMAN MODE"

        mode_text = self.font.render(
            mode,
            True,
            TEXT_COLOR,
        )

        self.screen.blit(score_text, (10, 10))
        self.screen.blit(
            mode_text,
            (WINDOW_WIDTH - 180, 10),
        )

    def draw_game_over(self, won=False):
        title = "YOU WIN!" if won else "GAME OVER"

        title_surface = self.large_font.render(
            title,
            True,
            TEXT_COLOR,
        )

        restart_surface = self.font.render(
            "Press R to restart",
            True,
            TEXT_COLOR,
        )

        title_rect = title_surface.get_rect(
            center=(WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 - 30)
        )

        restart_rect = restart_surface.get_rect(
            center=(WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 + 25)
        )

        self.screen.blit(title_surface, title_rect)
        self.screen.blit(restart_surface, restart_rect)

    def render(self, state, ai_mode, agent_stalled):
        self.screen.fill(BACKGROUND_COLOR)

        self.draw_grid()
        self.draw_snake(state["snake"])
        self.draw_food(state["food"])
        self.draw_hud(
            state["score"],
            ai_mode,
            agent_stalled,
        )

        if state["game_over"]:
            self.draw_game_over(state["won"])

        pg.display.flip()


class SnakeApplication:
    """Connects user input, game simulation and rendering."""

    def __init__(self):
        pg.init()

        self.agent = BFSAgent()
        self.ai_mode = True
        self.agent_stalled = False

        self.pending_action = None

        self.screen = pg.display.set_mode(
            (WINDOW_WIDTH, WINDOW_HEIGHT)
        )

        pg.display.set_caption("RL Lab - Snake")

        self.clock = pg.time.Clock()

        self.game = SnakeGame()
        self.renderer = SnakeRenderer(self.screen)

        self.running = True

        self.key_map = {
            pg.K_UP: UP,
            pg.K_w: UP,

            pg.K_RIGHT: RIGHT,
            pg.K_d: RIGHT,

            pg.K_DOWN: DOWN,
            pg.K_s: DOWN,

            pg.K_LEFT: LEFT,
            pg.K_a: LEFT,
        }

    def handle_events(self):
        """Process keyboard and window events."""

        action = None

        for event in pg.event.get():

            if event.type == pg.QUIT:
                self.running = False

            elif event.type == pg.KEYDOWN:

                if event.key == pg.K_ESCAPE:
                    self.running = False

                elif event.key == pg.K_r and self.game.game_over:
                    self.game.reset()
                    self.ai_mode = True
                    self.agent_stalled = False
                    self.pending_action = None

                elif event.key == pg.K_TAB:
                    self.ai_mode = not self.ai_mode
                    self.agent_stalled = False
                    self.pending_action = None

                elif event.key in self.key_map:
                    action = self.key_map[event.key]

        return action

    def run(self):
        """Main loop with independent rendering and simulation."""

        accumulator = 0.0

        while self.running:

            frame_time = self.clock.tick(RENDER_FPS) / 1000.0

            # Collect keyboard input.
            action = self.handle_events()

            if action is not None and not self.ai_mode:
                self.pending_action = action

            accumulator += frame_time

            # Advance simulation.
            while accumulator >= SIMULATION_DT:

                if not self.game.game_over and not self.agent_stalled:

                    if self.ai_mode:
                        state = self.game.get_state()
                        action = self.agent.get_action(state)

                        if action is None:
                            print(
                                f"No available action | "
                                f"Snake length: {len(state['snake'])} | "
                                f"Score: {state['score']}"
                            )

                            self.ai_mode = False
                            self.agent_stalled = True
                            self.pending_action = None

                        else:
                            self.game.step(action)

                    else:
                        self.game.step(self.pending_action)

                self.pending_action = None
                accumulator -= SIMULATION_DT

            # Render independently.
            state = self.game.get_state()

            self.renderer.render(
                state,
                self.ai_mode,
                self.agent_stalled,
            )

        pg.quit()


def main():
    application = SnakeApplication()
    application.run()


if __name__ == "__main__":
    main()
