import random
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from game.config import ROWS, COLS, MAX_TICKS
from game.simulation import reset_episode, run_tick


ACTIONS = {
    0: (0, 0),    # stay
    1: (0, -1),   # up
    2: (0, 1),    # down
    3: (-1, 0),   # left
    4: (1, 0),    # right
}


class SurvivalEnv(gym.Env):
    metadata = {"render_modes": ["human", None]}

    def __init__(self, render_mode=None):
        super().__init__()

        self.render_mode = render_mode

        self.action_space = spaces.Discrete(5)

        # Simple vector observation first.
        # Later you can replace this with a grid/CNN observation.
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(14,),
            dtype=np.float32,
        )

        self.agent = None
        self.weapons = None
        self.enemies = None
        self.gems = None
        self.wave = None
        self.kills = None
        self.xp = None
        self.xp_level = None
        self.tick_count = None
        self.agent_move_timer = None
        self.active_projectiles = None
        self.seen_tiles = None

        self.boss_alive = False
        self.last_level_up = False
        self.last_boss_win = False

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            random.seed(seed)

        (
            self.agent,
            self.weapons,
            self.enemies,
            self.gems,
            self.wave,
            self.kills,
            self.xp,
            self.xp_level,
            self.tick_count,
            self.agent_move_timer,
            self.active_projectiles,
            self.seen_tiles,
        ) = reset_episode()

        self.boss_alive = False
        self.last_level_up = False
        self.last_boss_win = False

        obs = self._get_obs()
        info = self._get_info()

        return obs, info

    def step(self, action):
        dx, dy = ACTIONS[int(action)]

        (
            self.agent,
            self.weapons,
            self.enemies,
            self.gems,
            self.wave,
            self.kills,
            self.xp,
            self.xp_level,
            self.tick_count,
            self.agent_move_timer,
            self.active_projectiles,
            self.seen_tiles,
            reward,
            episode_done,
            orbit_positions,
            self.boss_alive,
            self.last_level_up,
            self.last_boss_win,
        ) = run_tick(
            self.agent,
            self.weapons,
            self.enemies,
            self.gems,
            self.wave,
            self.kills,
            self.xp,
            self.xp_level,
            self.tick_count,
            self.agent_move_timer,
            self.active_projectiles,
            (dx, dy),
            self.seen_tiles,
            ep_stats=None,
        )

        obs = self._get_obs()

        terminated = bool(episode_done)
        truncated = bool(self.tick_count >= MAX_TICKS and not self.last_boss_win)

        info = self._get_info()
        info["level_up"] = self.last_level_up
        info["boss_win"] = self.last_boss_win
        info["boss_alive"] = self.boss_alive

        return obs, float(reward), terminated, truncated, info

    def _get_obs(self):
        ax = self.agent.x
        ay = self.agent.y

        nearest_enemy_dx = 0
        nearest_enemy_dy = 0
        nearest_enemy_dist = 0

        if self.enemies:
            nearest_enemy = min(
                self.enemies,
                key=lambda e: abs(e.x - ax) + abs(e.y - ay)
            )
            nearest_enemy_dx = nearest_enemy.x - ax
            nearest_enemy_dy = nearest_enemy.y - ay
            nearest_enemy_dist = abs(nearest_enemy_dx) + abs(nearest_enemy_dy)

        nearest_gem_dx = 0
        nearest_gem_dy = 0
        nearest_gem_dist = 0

        if self.gems:
            nearest_gem = min(
                self.gems,
                key=lambda g: abs(g[0] - ax) + abs(g[1] - ay)
            )
            nearest_gem_dx = nearest_gem[0] - ax
            nearest_gem_dy = nearest_gem[1] - ay
            nearest_gem_dist = abs(nearest_gem_dx) + abs(nearest_gem_dy)

        obs = np.array([
            ax / COLS,
            ay / ROWS,
            self.agent.hp / 100.0,

            nearest_enemy_dx / COLS,
            nearest_enemy_dy / ROWS,
            nearest_enemy_dist / (ROWS + COLS),

            nearest_gem_dx / COLS,
            nearest_gem_dy / ROWS,
            nearest_gem_dist / (ROWS + COLS),

            self.wave / 20.0,
            self.kills / 100.0,
            self.xp / 100.0,
            self.xp_level / 20.0,
            self.tick_count / MAX_TICKS,
        ], dtype=np.float32)

        return np.clip(obs, -1.0, 1.0)

    def _get_info(self):
        return {
            "hp": self.agent.hp,
            "wave": self.wave,
            "kills": self.kills,
            "xp": self.xp,
            "xp_level": self.xp_level,
            "tick_count": self.tick_count,
            "num_enemies": len(self.enemies),
            "num_gems": len(self.gems),
            "weapons": list(self.weapons.keys()),
        }

    def render(self):
        # Add Pygame rendering later.
        pass

    def close(self):
        pass