# Adapted from https://github.com/Farama-Foundation/Gymnasium/blob/8161d7d0a025ef53598c7c845ad583c168e6db36/gymnasium/envs/toy_text/frozen_lake.py.
#
# General structure is the same. However, board state and state changes and map generation work differently.
# Original license: MIT

import os.path
from typing import SupportsFloat, Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import Env, spaces
from gymnasium.core import ActType, ObsType, RenderFrame
from gymnasium.utils import seeding
from loguru import logger as log
from numpy.random import Generator

from islandrl.utils.logging import trace


@trace
def generate_random_map(size: int = 5, seed: Optional[int] = None) -> np.array:
    def draw_coord(gen: Generator):
        coord = gen.integers(low=1, high=size), r.integers(low=1, high=size)

        with log.contextualize(coord=coord):
            log.debug(f"generated coordinate")

        return coord

    # Fix the seed we want to use.
    r, _ = seeding.np_random(seed)

    banana_coord = draw_coord(r)

    # In case we draw the same coordinates, we need to redraw.
    player_coord = None
    while player_coord is None or banana_coord == player_coord:
        player_coord = draw_coord(r)

    board = np.full(shape=(size, size), fill_value="·")
    board[player_coord] = "P"
    board[banana_coord] = "B"

    log.debug("generated map", map=board)
    return board, player_coord, banana_coord


@trace
def generate_fixed_map(size: int = 5, seed: Optional[int] = None) -> np.array:
    board = np.full(shape=(size, size), fill_value="·")
    player_pos = (0, 0)
    banana_pos = (size - 1, size - 1)

    board[player_pos] = "P"
    board[banana_pos] = "B"

    log.debug("generated fixed map", map=board)
    return board, player_pos, banana_pos


LEFT = 0
DOWN = 1
RIGHT = 2
UP = 3


class BananaEnv0(Env):
    metadata = {"render_modes": ["ansi", "rgb_array"], "render_fps": 4}

    def __init__(self, size: int = 5, render_mode: str = "ansi", version: int = 0):
        assert version in [0, 1], "Version must be either 0 or 1."

        self.size = size
        self.render_mode = render_mode
        self.reward_range = (0, 1)

        # Setup action and observation spaces.
        num_actions = 4
        num_positions = size * size
        self.action_space = spaces.Discrete(num_actions)
        self.observation_space = spaces.Discrete(num_positions) if version == 0 else spaces.MultiDiscrete(
            [num_positions, num_positions])

        # Pygame-specific stuff.
        self.window_size = (min(64 * size, 512), min(64 * size, 512))
        self.window_surface = None
        self.tile_size = (
            self.window_size[0] // self.size,
            self.window_size[1] // self.size,
        )
        self.agent_sprite = None
        self.bg_sprite = None
        self.goal_sprite = None

        # Counter to keep track the number of episodes that finished.
        self._episodes = 1
        self._version = version

    def _init_state(self, seed: Optional[int] = None):
        if self._version == 0:
            self.board, self.player_pos, self.banana_pos = generate_fixed_map(self.size)
        if self._version == 1:
            self.board, self.player_pos, self.banana_pos = generate_random_map(self.size, seed)

    @trace
    def step(
            self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        # Get the current position.
        row, col = self.player_pos

        # Determine new position based on action.
        truncated = False
        if action == LEFT:
            truncated = col - 1 < 0
            col = max(col - 1, 0)
        elif action == DOWN:
            truncated = row + 1 >= self.size
            row = min(row + 1, self.size - 1)
        elif action == RIGHT:
            truncated = col + 1 >= self.size
            col = min(col + 1, self.size - 1)
        elif action == UP:
            truncated = row - 1 < 0
            row = max(row - 1, 0)

        log.debug("processing action", action=action, truncated=truncated)

        # Update player position.
        new_player_pos = (row, col)
        log.debug("new player position", pos=new_player_pos, index=coord_to_index(new_player_pos, self.size))

        self.board[self.player_pos] = "·"  # Clear the old player position
        self.board[new_player_pos] = "P"  # Set the new player position
        self.player_pos = new_player_pos

        # Check if the player found the banana.
        terminated = self.player_pos == self.banana_pos
        reward = 1.0 if terminated else 0.0

        log.debug("finished step", terminated=terminated, reward=reward)

        # Generate the new observation (flatten the board and find the player's index).
        observation = self._get_obs()

        return observation, reward, terminated and not truncated, truncated, {}

    @trace
    def reset(
            self,
            *,
            seed: Optional[int] = None,
            options: Optional[dict] = None,
    ):
        # Reset the seed and ensure reproducible behavior.
        super().reset(seed=seed)
        self.action_space.seed(seed)

        self._init_state(seed)
        self._episodes += 1

        return self._get_obs(), {}

    @trace
    def render(self) -> RenderFrame:
        if self.render_mode is None:
            assert self.spec is not None
            gym.logger.warn(
                "You are calling render method without specifying any render mode. "
                "You can specify the render_mode at initialization, "
                f'e.g. gym.make("{self.spec.id}", render_mode="rgb_array")'
            )
            return

        if self.render_mode == "ansi":
            return self._render_text()
        else:
            return self._render_gui(self.render_mode)

    def _render_text(self) -> str:
        return str(self.board)

    def _render_gui(self, render_mode: str) -> RenderFrame:
        import pygame as p

        # Singleton window instance.
        if self.window_surface is None:
            self._init_pygame()

        state = self.board.tolist()

        # Iterate over each position inside our board...
        for x in range(self.size):
            for y in range(self.size):
                # ... construct the bounding rectangle for the tile itself.
                pos = (x * self.tile_size[0], y * self.tile_size[1])
                rect = (*pos, *self.tile_size)

                # ... every tile has a background sprite.
                self.window_surface.blit(self.bg_sprite, pos)
                # ... then, for the given tile, draw the agent or the goal over it.
                if state[x][y] == "B":
                    self.window_surface.blit(self.goal_sprite, pos)
                if state[x][y] == "P":
                    self.window_surface.blit(self.agent_sprite, pos)

                # ... draw them to the window.
                p.draw.rect(self.window_surface, (180, 200, 230), rect, 1)

        # TODO: implement human?
        if render_mode == "rgb_array":
            return np.transpose(
                np.array(p.surfarray.pixels3d(self.window_surface)), (1, 0, 2)
            )

    def _init_pygame(self):
        import pygame as p

        self.window_surface = p.Surface(self.window_size)
        self.clock = p.time.Clock()
        self.agent_sprite = p.transform.scale(
            p.image.load(os.path.join(os.path.dirname(__file__), "assets/agent.png")),
            self.tile_size,
        )
        self.bg_sprite = p.transform.scale(
            p.image.load(os.path.join(os.path.dirname(__file__), "assets/bg.png")),
            self.tile_size,
        )
        self.goal_sprite = p.transform.scale(
            p.image.load(os.path.join(os.path.dirname(__file__), "assets/goal.png")),
            self.tile_size,
        )

    def _get_obs(self):
        assert len(self.board.tolist()) != 0, "Board is empty."

        return np.array([coord_to_index(self.player_pos, self.size), coord_to_index(self.banana_pos, self.size)])

    def close(self):
        pass


def coord_to_index(coord: tuple[int, int], board_size: int) -> int:
    return coord[0] * board_size + coord[1]


def index_to_coord(index: int, board_size: int) -> tuple[int, int]:
    return index // board_size, index % board_size


def register_envs():
    from gymnasium.envs.registration import register

    register(
        id="Banana-v0",
        entry_point="islandrl.env.banana:BananaEnv0",
        max_episode_steps=100,
        reward_threshold=0.70,
    )

    register(
        id="Banana-v1",
        entry_point="islandrl.env.banana:BananaEnv0",
        max_episode_steps=100,
        reward_threshold=0.70,
        kwargs={'version': 1},
    )
