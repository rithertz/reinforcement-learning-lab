import pygame as pg

from .renderer import SnakeRenderer
from .agents.bfs_agent import BFSAgent
from .game import SnakeGame
from .settings import (
    RENDER_FPS,
    SIMULATION_DT,
    WINDOW_WIDTH,
    WINDOW_HEIGHT,
    UP,
    RIGHT,
    DOWN,
    LEFT,
)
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
