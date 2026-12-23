import pygame as pg

from .settings import (
    WINDOW_WIDTH,
    WINDOW_HEIGHT,
    CELL_SIZE,
    BACKGROUND_COLOR,
    SNAKE_COLOR,
    SNAKE_HEAD_COLOR,
    FOOD_COLOR,
    GRID_COLOR,
    TEXT_COLOR,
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