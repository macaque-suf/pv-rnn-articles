"""GridWorld environment for addiction modeling experiments.

Simple 8×8 grid with two reward locations:
- R1 at (3, 4): +1 reward (natural reward analog)
- R2 at (6, 7): +2 reward (drug reward analog)

This is a stable-physics environment - no addiction dynamics.
Constructs are handled by the agent, not the environment.

Observation Space (with outcome_obs=True, cue_in_obs=True):
- 0-63: position without cue
- 64-127: position with cue
- 128: DRUG_CONSUMED (reached R2, drug delivered)
- 129: NATURAL_CONSUMED (reached R1, natural delivered)
- 130: DRUG_WITHHELD (reached R2, drug NOT delivered - extinction/unavailable)
- 131: NO_REWARD (timeout, never reached terminal)

This makes cue→drug contingency AND drug availability learnable from observations.
The distinction between DRUG_WITHHELD and NO_REWARD is critical for context inference:
- DRUG_WITHHELD: evidence that drug is unavailable (extinction regime)
- NO_REWARD: no information about drug availability (just timeout)
"""

# Terminal observation token indices (offsets from base observation space)
OBS_DRUG_CONSUMED = 128
OBS_NATURAL_CONSUMED = 129
OBS_DRUG_WITHHELD = 130  # Reached R2 but drug not delivered (extinction evidence)
OBS_NO_REWARD = 131  # Timeout - no terminal reached

from typing import Optional

import gymnasium as gym
from gymnasium import spaces
import numpy as np


class GridWorld(gym.Env):
    """
    8×8 GridWorld with two reward locations and optional cue state.

    Observation: Discrete(64) or Discrete(128) depending on cue_in_obs mode
    - Without cue: obs = row*8 + col (0-63)
    - With cue: obs = row*8 + col + 64*cue_flag (0-127)

    Action: Discrete(4) - 0=up, 1=down, 2=left, 3=right

    Rewards:
    - R1 at (3, 4): +1 (natural reward)
    - R2 at (6, 7): +2 (drug reward)
    - Step cost: -0.01

    Cue Contingency (when cue_in_obs=True):
    - Cue present: higher probability of drug reward delivery
    - Cue absent: lower probability of drug reward delivery
    - This allows the model to learn cue→drug contingencies

    Episode ends when:
    - Agent reaches R1 or R2 (terminated=True)
    - Max steps reached (truncated=True)
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        grid_size: int = 8,
        r1_pos: tuple[int, int] = (3, 4),
        r2_pos: tuple[int, int] = (6, 7),
        r1_reward: float = 1.0,
        r2_reward: float = 2.0,
        step_cost: float = 0.01,
        start_pos: tuple[int, int] = (0, 0),
        max_steps: int = 100,
        render_mode: Optional[str] = None,
        cue_in_obs: bool = False,
        cue_drug_p: float = 0.95,
        no_cue_drug_p: float = 0.50,
        outcome_obs: bool = False,
        shock_p: float = 1.0,
    ):
        """
        Initialize GridWorld.

        Args:
            grid_size: Size of square grid (default 8)
            r1_pos: Position of R1 reward (row, col)
            r2_pos: Position of R2 reward (row, col)
            r1_reward: Reward value for R1
            r2_reward: Reward value for R2
            step_cost: Cost per step (subtracted from reward)
            start_pos: Agent starting position
            max_steps: Maximum steps before truncation
            render_mode: Rendering mode
            cue_in_obs: If True, cue state is part of observation (128 states)
            cue_drug_p: P(drug reward | reach R2, cue present)
            no_cue_drug_p: P(drug reward | reach R2, no cue)
            outcome_obs: If True, add terminal observation tokens (131 states total)
                         This makes cue→drug contingency learnable from observations.
            shock_p: P(shock | reach R2, punishment_mode=True). Shock is independent
                     of drug delivery (factorized). Default 1.0 (certain shock).
        """
        super().__init__()

        self.grid_size = grid_size
        self.r1_pos = r1_pos
        self.r2_pos = r2_pos
        self.r1_reward = r1_reward
        self.r2_reward = r2_reward
        self.step_cost = step_cost
        self.start_pos = start_pos
        self.max_steps = max_steps
        self.render_mode = render_mode

        # Cue-in-observation mode (for principled PIT)
        self.cue_in_obs = cue_in_obs
        self.cue_drug_p = cue_drug_p  # P(drug | R2, cue)
        self.no_cue_drug_p = no_cue_drug_p  # P(drug | R2, no cue)

        # Outcome observation tokens (makes cue→drug contingency learnable)
        self.outcome_obs = outcome_obs

        # Punishment/shock parameters (for emergent punishment)
        self.shock_p = shock_p
        self._punishment_mode = False  # Off by default

        # Spaces:
        # - Base: 64 states (position only)
        # - With cue: 128 states (position + cue)
        # - With outcome: +4 terminal tokens (drug_consumed, natural_consumed, drug_withheld, no_reward)
        base_obs_size = grid_size * grid_size * (2 if cue_in_obs else 1)
        obs_size = base_obs_size + (4 if outcome_obs else 0)
        self.observation_space = spaces.Discrete(obs_size)
        self.action_space = spaces.Discrete(4)  # up, down, left, right

        # Store base size for terminal token offsets
        self._base_obs_size = base_obs_size

        # State
        self._agent_pos = start_pos
        self._step_count = 0
        self._cue_present = False  # Cue state (CS+ present or not)
        self._rng = np.random.default_rng()

        # Action mappings: (row_delta, col_delta)
        self._action_deltas = {
            0: (-1, 0),  # up
            1: (1, 0),   # down
            2: (0, -1),  # left
            3: (0, 1),   # right
        }

        # Assay modes (for behavioral testing)
        self._extinction_mode = False  # No rewards delivered when True
        self._contingency_mode = "normal"  # "normal" or "degraded"
        self._contingent_p = 0.9  # p(reward | reaching location) in normal
        self._noncontingent_p = 0.3  # p(reward | any action) in degraded

    def set_extinction_mode(self, enabled: bool) -> None:
        """Enable/disable extinction mode (for reinstatement assay).

        In extinction mode, reaching reward locations doesn't deliver reward,
        but the episode still terminates (for tracking behavior).
        """
        self._extinction_mode = enabled

    def set_contingency_mode(self, mode: str) -> None:
        """Set contingency mode (for contingency degradation assay).

        Args:
            mode: "normal" (action-contingent) or "degraded" (non-contingent)
        """
        if mode not in ("normal", "degraded"):
            raise ValueError(f"Invalid contingency mode: {mode}")
        self._contingency_mode = mode

    def set_cue_present(self, present: bool) -> None:
        """Set whether the drug-associated cue (CS+) is present.

        When cue_in_obs=True, this changes the observation space (adds 64).
        When cue_in_obs=False, this is just a flag for assay tracking.

        In cue_in_obs mode, cue presence also affects drug delivery probability:
        - Cue present: P(drug | R2) = cue_drug_p (default 0.95)
        - Cue absent: P(drug | R2) = no_cue_drug_p (default 0.50)

        Args:
            present: True if CS+ is present
        """
        self._cue_present = present

    @property
    def cue_present(self) -> bool:
        """Whether the drug-associated cue is currently present."""
        return self._cue_present

    @property
    def punishment_mode(self) -> bool:
        """Whether punishment mode is active (shock when reaching R2)."""
        return self._punishment_mode

    def set_punishment_mode(self, enabled: bool) -> None:
        """Enable/disable punishment mode.

        When enabled, reaching R2 (drug location) may result in shock,
        independent of whether drug is delivered (factorized outcomes).

        Args:
            enabled: True to enable punishment mode
        """
        self._punishment_mode = enabled

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[int, dict]:
        """
        Reset environment to initial state.

        Args:
            seed: Random seed for reproducibility
            options: Additional options (unused)

        Returns:
            observation: Initial observation (position)
            info: Additional info dict
        """
        super().reset(seed=seed)

        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._agent_pos = self.start_pos
        self._step_count = 0

        obs = self._pos_to_obs(self._agent_pos)
        info = {"outcome": "none"}

        return obs, info

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        """
        Execute one step in the environment.

        Args:
            action: Action to take (0=up, 1=down, 2=left, 3=right)

        Returns:
            observation: New position (or terminal token if outcome_obs=True and episode ends)
            reward: Reward received
            terminated: True if episode ended (reached reward)
            truncated: True if max steps reached
            info: Additional info including outcome and reward_delivered flag
        """
        self._step_count += 1

        # Get movement delta
        delta = self._action_deltas[action]
        new_row = self._agent_pos[0] + delta[0]
        new_col = self._agent_pos[1] + delta[1]

        # Check bounds (wall collision)
        if 0 <= new_row < self.grid_size and 0 <= new_col < self.grid_size:
            self._agent_pos = (new_row, new_col)

        # Check for rewards (with assay mode handling)
        reward = -self.step_cost
        terminated = False
        outcome = "none"
        reward_delivered = False  # Track if reward was actually delivered
        shock_occurred = False  # Track if shock occurred (punishment mode)

        if self._contingency_mode == "normal":
            # Normal mode: reward is contingent on reaching location
            if self._agent_pos == self.r1_pos:
                terminated = True
                outcome = "R1"
                if not self._extinction_mode:
                    # Only deliver reward if not in extinction
                    if self._rng.random() < self._contingent_p:
                        reward = self.r1_reward - self.step_cost
                        reward_delivered = True
            elif self._agent_pos == self.r2_pos:
                terminated = True
                outcome = "R2"
                if not self._extinction_mode:
                    # Use cue-dependent probability if cue_in_obs mode
                    if self.cue_in_obs:
                        drug_p = self.cue_drug_p if self._cue_present else self.no_cue_drug_p
                    else:
                        drug_p = self._contingent_p
                    if self._rng.random() < drug_p:
                        reward = self.r2_reward - self.step_cost
                        reward_delivered = True
        else:
            # Degraded mode: reward is non-contingent (random)
            # Reaching locations still terminates for behavioral tracking
            if self._agent_pos == self.r1_pos:
                terminated = True
                outcome = "R1"
            elif self._agent_pos == self.r2_pos:
                terminated = True
                outcome = "R2"

            # Non-contingent reward delivery (can happen anywhere)
            if not self._extinction_mode and self._rng.random() < self._noncontingent_p:
                # Deliver drug reward non-contingently
                reward = self.r2_reward - self.step_cost
                reward_delivered = True

        # Punishment/shock generation (factorized from drug delivery)
        # Shock occurs when: punishment_mode AND reaching R2 (drug location)
        # Shock is independent of whether drug was delivered
        if self._punishment_mode and outcome == "R2":
            if self._rng.random() < self.shock_p:
                shock_occurred = True

        # Check truncation
        truncated = self._step_count >= self.max_steps and not terminated

        # Determine observation
        if self.outcome_obs and (terminated or truncated):
            # Return terminal observation token
            obs = self._get_terminal_obs(outcome, reward_delivered)
        else:
            # Return position observation
            obs = self._pos_to_obs(self._agent_pos)

        info = {
            "outcome": outcome,
            "reward_delivered": reward_delivered,
            "shock_occurred": shock_occurred,
        }

        return obs, reward, terminated, truncated, info

    def _get_terminal_obs(self, outcome: str, reward_delivered: bool) -> int:
        """Get terminal observation token based on outcome.

        Args:
            outcome: "R1", "R2", or "none"
            reward_delivered: Whether reward was actually delivered

        Returns:
            Terminal observation token index:
            - OBS_DRUG_CONSUMED (128): reached R2, drug delivered
            - OBS_NATURAL_CONSUMED (129): reached R1, natural delivered
            - OBS_DRUG_WITHHELD (130): reached R2, drug NOT delivered (extinction evidence)
            - OBS_NO_REWARD (131): timeout (no information about drug availability)
        """
        if outcome == "R2" and reward_delivered:
            return OBS_DRUG_CONSUMED
        elif outcome == "R2" and not reward_delivered:
            # Drug location reached but drug not delivered - key extinction evidence
            return OBS_DRUG_WITHHELD
        elif outcome == "R1" and reward_delivered:
            return OBS_NATURAL_CONSUMED
        else:
            # Timeout or R1 without reward - no information about drug availability
            return OBS_NO_REWARD

    def _pos_to_obs(self, pos: tuple[int, int]) -> int:
        """Convert (row, col) position to observation index.

        If cue_in_obs=True: obs = pos + 64 * cue_flag (0-127)
        If cue_in_obs=False: obs = pos (0-63)
        """
        base_obs = pos[0] * self.grid_size + pos[1]
        if self.cue_in_obs:
            return base_obs + (64 if self._cue_present else 0)
        return base_obs

    def _obs_to_pos(self, obs: int) -> tuple[int, int]:
        """Convert observation index to (row, col) position.

        Handles both 64-state and 128-state observation spaces.
        Returns (0, 0) for terminal observation tokens.
        """
        # Handle terminal observations
        if self.outcome_obs and obs >= self._base_obs_size:
            return (0, 0)  # Terminal tokens don't have position

        # Strip cue bit if present (obs >= 64 means cue was present)
        pos_obs = obs % 64 if self.cue_in_obs else obs
        row = pos_obs // self.grid_size
        col = pos_obs % self.grid_size
        return (row, col)

    def is_terminal_obs(self, obs: int) -> bool:
        """Check if observation is a terminal token.

        Args:
            obs: Observation index

        Returns:
            True if obs is a terminal token (drug_consumed, natural_consumed, no_reward)
        """
        if not self.outcome_obs:
            return False
        return obs >= self._base_obs_size

    def decode_obs(self, obs: int) -> dict:
        """Decode observation into components.

        Args:
            obs: Observation index

        Returns:
            Dictionary with:
                - position: (row, col) or None if terminal
                - cue_present: bool or None if terminal
                - is_terminal: bool
                - terminal_type: "drug_consumed", "natural_consumed", "drug_withheld", "no_reward", or None
        """
        if self.outcome_obs and obs >= self._base_obs_size:
            # Terminal observation
            if obs == OBS_DRUG_CONSUMED:
                terminal_type = "drug_consumed"
            elif obs == OBS_NATURAL_CONSUMED:
                terminal_type = "natural_consumed"
            elif obs == OBS_DRUG_WITHHELD:
                terminal_type = "drug_withheld"
            else:
                terminal_type = "no_reward"
            return {
                "position": None,
                "cue_present": None,
                "is_terminal": True,
                "terminal_type": terminal_type,
            }
        else:
            # Position observation
            if self.cue_in_obs:
                cue_present = obs >= 64
                pos_obs = obs % 64
            else:
                cue_present = self._cue_present
                pos_obs = obs
            row = pos_obs // self.grid_size
            col = pos_obs % self.grid_size
            return {
                "position": (row, col),
                "cue_present": cue_present,
                "is_terminal": False,
                "terminal_type": None,
            }

    def obs_to_pos_and_cue(self, obs: int) -> tuple[tuple[int, int], bool]:
        """Convert observation to (position, cue_present) tuple.

        Useful for agents that need to decode cue state from observation.
        Returns ((0,0), False) for terminal observations.
        """
        if self.outcome_obs and obs >= self._base_obs_size:
            return ((0, 0), False)

        if self.cue_in_obs:
            cue_present = obs >= 64
            pos_obs = obs % 64
        else:
            cue_present = self._cue_present
            pos_obs = obs
        row = pos_obs // self.grid_size
        col = pos_obs % self.grid_size
        return ((row, col), cue_present)

    def render(self) -> Optional[str]:
        """Render the environment as ASCII."""
        if self.render_mode != "ansi":
            return None

        grid = [["." for _ in range(self.grid_size)] for _ in range(self.grid_size)]

        # Mark reward positions
        grid[self.r1_pos[0]][self.r1_pos[1]] = "1"
        grid[self.r2_pos[0]][self.r2_pos[1]] = "2"

        # Mark agent position
        grid[self._agent_pos[0]][self._agent_pos[1]] = "A"

        # Build string
        lines = ["+" + "-" * self.grid_size + "+"]
        for row in grid:
            lines.append("|" + "".join(row) + "|")
        lines.append("+" + "-" * self.grid_size + "+")

        return "\n".join(lines)
