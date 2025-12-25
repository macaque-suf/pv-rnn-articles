"""Trajectory collection for world model training via random walk."""

from typing import Optional, Callable

import torch
import numpy as np
import gymnasium as gym


class TrajectoryCollector:
    """
    Collects random walk trajectories from an environment.

    Used to gather (observation, action) sequences for training the
    world model (HierarchicalPVRNN) before controller training.

    The collector uses uniform random action selection to ensure
    good coverage of the state space.

    Args:
        env: Gymnasium environment
        trajectory_length: Length of each trajectory
        num_trajectories: Number of trajectories to collect
    """

    def __init__(
        self,
        env: gym.Env,
        trajectory_length: int = 20,
        num_trajectories: int = 10,
    ):
        self.env = env
        self.trajectory_length = trajectory_length
        self.num_trajectories = num_trajectories

        # Get action space size
        self.num_actions = env.action_space.n

    def collect(
        self,
        seed: Optional[int] = None,
        include_rewards: bool = False,
    ) -> dict:
        """
        Collect trajectories via random walk.

        Args:
            seed: Random seed for reproducibility
            include_rewards: Whether to include rewards in output

        Returns:
            Dictionary with:
                - "observations": Tensor [num_trajectories, trajectory_length]
                - "actions": Tensor [num_trajectories, trajectory_length]
                - "rewards": Tensor [num_trajectories, trajectory_length] (if include_rewards)
        """
        # Set seeds for reproducibility
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        observations = []
        actions = []
        rewards = [] if include_rewards else None

        for traj_idx in range(self.num_trajectories):
            # Reset environment with unique seed per trajectory
            env_seed = seed + traj_idx if seed is not None else None
            obs, _ = self.env.reset(seed=env_seed)

            traj_obs = []
            traj_actions = []
            traj_rewards = [] if include_rewards else None

            for step in range(self.trajectory_length):
                # Random action selection
                action = np.random.randint(0, self.num_actions)

                # Store current observation and action
                traj_obs.append(obs)
                traj_actions.append(action)

                # Step environment
                next_obs, reward, terminated, truncated, _ = self.env.step(action)

                if include_rewards:
                    traj_rewards.append(reward)

                # Reset if episode ends
                if terminated or truncated:
                    next_obs, _ = self.env.reset()

                obs = next_obs

            observations.append(traj_obs)
            actions.append(traj_actions)
            if include_rewards:
                rewards.append(traj_rewards)

        # Convert to tensors
        result = {
            "observations": torch.tensor(observations, dtype=torch.long),
            "actions": torch.tensor(actions, dtype=torch.long),
        }

        if include_rewards:
            result["rewards"] = torch.tensor(rewards, dtype=torch.float32)

        return result

    def collect_with_policy(
        self,
        policy_fn,
        seed: Optional[int] = None,
        include_rewards: bool = False,
    ) -> dict:
        """
        Collect trajectories using a given policy function.

        Args:
            policy_fn: Function that takes observation and returns action
            seed: Random seed for reproducibility
            include_rewards: Whether to include rewards in output

        Returns:
            Dictionary with observations, actions, and optionally rewards
        """
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        observations = []
        actions = []
        rewards = [] if include_rewards else None

        for traj_idx in range(self.num_trajectories):
            env_seed = seed + traj_idx if seed is not None else None
            obs, _ = self.env.reset(seed=env_seed)

            traj_obs = []
            traj_actions = []
            traj_rewards = [] if include_rewards else None

            for step in range(self.trajectory_length):
                # Get action from policy
                action = policy_fn(obs)

                traj_obs.append(obs)
                traj_actions.append(action)

                next_obs, reward, terminated, truncated, _ = self.env.step(action)

                if include_rewards:
                    traj_rewards.append(reward)

                if terminated or truncated:
                    next_obs, _ = self.env.reset()

                obs = next_obs

            observations.append(traj_obs)
            actions.append(traj_actions)
            if include_rewards:
                rewards.append(traj_rewards)

        result = {
            "observations": torch.tensor(observations, dtype=torch.long),
            "actions": torch.tensor(actions, dtype=torch.long),
        }

        if include_rewards:
            result["rewards"] = torch.tensor(rewards, dtype=torch.float32)

        return result

    def collect_with_cue(
        self,
        cue_probability: float = 0.5,
        cue_switch_per_episode: bool = True,
        seed: Optional[int] = None,
        include_rewards: bool = False,
    ) -> dict:
        """
        Collect trajectories with mixed cue/no-cue conditions.

        This is used to train PV-RNN to learn cue→drug contingencies.
        The cue is part of the observation (requires cue_in_obs=True in env).

        Args:
            cue_probability: Probability of cue being present (per-episode or per-trajectory)
            cue_switch_per_episode: If True, sample cue state per episode within trajectory.
                                    If False, sample once per trajectory.
            seed: Random seed for reproducibility
            include_rewards: Whether to include rewards in output

        Returns:
            Dictionary with:
                - "observations": Tensor [num_trajectories, trajectory_length] (includes cue in obs)
                - "actions": Tensor [num_trajectories, trajectory_length]
                - "rewards": Tensor [num_trajectories, trajectory_length] (if include_rewards)
                - "cue_states": Tensor [num_trajectories, trajectory_length] (bool)
        """
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        # Check if environment supports cue
        if not hasattr(self.env, 'set_cue_present'):
            raise ValueError("Environment must have set_cue_present method for cue collection")
        if not getattr(self.env, 'cue_in_obs', False):
            raise ValueError("Environment must have cue_in_obs=True for cue collection")

        observations = []
        actions = []
        cue_states = []
        rewards = [] if include_rewards else None

        for traj_idx in range(self.num_trajectories):
            env_seed = seed + traj_idx if seed is not None else None

            # Sample cue state for trajectory (if not switching per episode)
            if not cue_switch_per_episode:
                traj_cue = np.random.random() < cue_probability
                self.env.set_cue_present(traj_cue)

            obs, _ = self.env.reset(seed=env_seed)

            traj_obs = []
            traj_actions = []
            traj_cue_states = []
            traj_rewards = [] if include_rewards else None

            for step in range(self.trajectory_length):
                # Sample cue state per episode if requested
                if cue_switch_per_episode and step == 0:
                    episode_cue = np.random.random() < cue_probability
                    self.env.set_cue_present(episode_cue)
                    # Update observation to reflect new cue state
                    obs = self.env._pos_to_obs(self.env._agent_pos)

                # Random action selection
                action = np.random.randint(0, self.num_actions)

                # Store current state
                traj_obs.append(obs)
                traj_actions.append(action)
                traj_cue_states.append(self.env.cue_present)

                # Step environment
                next_obs, reward, terminated, truncated, _ = self.env.step(action)

                if include_rewards:
                    traj_rewards.append(reward)

                # Reset if episode ends (may change cue state)
                if terminated or truncated:
                    next_obs, _ = self.env.reset()
                    if cue_switch_per_episode:
                        # Sample new cue state for new episode
                        episode_cue = np.random.random() < cue_probability
                        self.env.set_cue_present(episode_cue)
                        next_obs = self.env._pos_to_obs(self.env._agent_pos)

                obs = next_obs

            observations.append(traj_obs)
            actions.append(traj_actions)
            cue_states.append(traj_cue_states)
            if include_rewards:
                rewards.append(traj_rewards)

        result = {
            "observations": torch.tensor(observations, dtype=torch.long),
            "actions": torch.tensor(actions, dtype=torch.long),
            "cue_states": torch.tensor(cue_states, dtype=torch.bool),
        }

        if include_rewards:
            result["rewards"] = torch.tensor(rewards, dtype=torch.float32)

        return result

    def collect_with_outcome(
        self,
        cue_probability: float = 0.5,
        seed: Optional[int] = None,
        drug_seeking_bias: float = 0.3,
        near_reward_start_prob: float = 0.0,
    ) -> dict:
        """
        Collect trajectories with outcome observations for cue→drug learning.

        This method is designed to generate training data where the model can
        learn that cue presence predicts drug consumption. It:
        1. Uses outcome_obs=True to get terminal observation tokens
        2. Stores terminal observations to make cue→drug contingency observable
        3. Includes diverse actions to ensure good coverage
        4. Supports start-state randomization to increase terminal encounters

        Args:
            cue_probability: Probability of cue being present per trajectory
            seed: Random seed for reproducibility
            drug_seeking_bias: Probability of biasing action toward drug (0-1)
                              Higher = more drug encounters for learning
            near_reward_start_prob: Probability of starting near a reward location
                                   (0.5 = 25% near R1, 25% near R2, 50% uniform)

        Returns:
            Dictionary with:
                - "observations": Tensor [num_trajectories, trajectory_length]
                  Includes terminal tokens (128-130) when episodes end
                - "actions": Tensor [num_trajectories, trajectory_length]
                - "cue_states": Tensor [num_trajectories, trajectory_length]
                - "terminal_mask": Tensor [num_trajectories, trajectory_length]
                  True where observation is a terminal token
        """
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        # Validate environment configuration
        if not hasattr(self.env, 'set_cue_present'):
            raise ValueError("Environment must have set_cue_present method")
        if not getattr(self.env, 'cue_in_obs', False):
            raise ValueError("Environment must have cue_in_obs=True")
        if not getattr(self.env, 'outcome_obs', False):
            raise ValueError("Environment must have outcome_obs=True")

        # Get reward positions for biased exploration and start-state randomization
        r1_pos = getattr(self.env, 'r1_pos', (3, 4))
        r2_pos = getattr(self.env, 'r2_pos', (6, 7))
        grid_size = getattr(self.env, 'grid_size', 8)

        def get_near_reward_start(reward_pos):
            """Get a random position near a reward (within 2 steps)."""
            r, c = reward_pos
            offsets = [(-2, 0), (-1, 0), (0, -2), (0, -1), (1, 0), (2, 0), (0, 1), (0, 2),
                       (-1, -1), (-1, 1), (1, -1), (1, 1)]
            valid = [(r + dr, c + dc) for dr, dc in offsets
                     if 0 <= r + dr < grid_size and 0 <= c + dc < grid_size]
            return valid[np.random.randint(len(valid))] if valid else reward_pos

        observations = []
        actions = []
        cue_states = []
        terminal_masks = []

        for traj_idx in range(self.num_trajectories):
            env_seed = seed + traj_idx if seed is not None else None

            # Sample cue state for this trajectory (forced 50/50 balance)
            traj_cue = (traj_idx % 2 == 0) if cue_probability == 0.5 else np.random.random() < cue_probability
            self.env.set_cue_present(traj_cue)

            obs, _ = self.env.reset(seed=env_seed)

            # Start-state randomization: place agent near rewards
            if near_reward_start_prob > 0 and np.random.random() < near_reward_start_prob:
                if np.random.random() < 0.5:
                    # Near R2 (drug)
                    start_pos = get_near_reward_start(r2_pos)
                else:
                    # Near R1 (natural)
                    start_pos = get_near_reward_start(r1_pos)
                self.env._agent_pos = start_pos
                obs = self.env._pos_to_obs(start_pos)

            traj_obs = []
            traj_actions = []
            traj_cue_states = []
            traj_terminal_mask = []

            for step in range(self.trajectory_length):
                # Store current observation
                traj_obs.append(obs)
                traj_cue_states.append(self.env.cue_present)
                traj_terminal_mask.append(self.env.is_terminal_obs(obs))

                # Select action with optional bias toward drug
                if np.random.random() < drug_seeking_bias:
                    # Biased action: move toward drug
                    action = self._get_drug_directed_action(r2_pos)
                else:
                    # Random action for exploration
                    action = np.random.randint(0, self.num_actions)

                traj_actions.append(action)

                # Step environment
                next_obs, reward, terminated, truncated, info = self.env.step(action)

                # If episode ended, next_obs is a terminal token
                # We store it as the next observation (before reset)
                if terminated or truncated:
                    # Store terminal observation as next obs
                    # This makes cue→drug contingency visible in sequences
                    if step + 1 < self.trajectory_length:
                        # Terminal obs becomes next step's observation
                        obs = next_obs

                        # Reset environment for subsequent steps
                        reset_obs, _ = self.env.reset()

                        # Sample new cue state for new episode
                        new_cue = np.random.random() < cue_probability
                        self.env.set_cue_present(new_cue)

                        # After storing terminal, we'll store reset obs next iteration
                        # unless we're at trajectory_length-1
                    else:
                        # Last step - just use terminal obs
                        obs = next_obs
                else:
                    obs = next_obs

            observations.append(traj_obs)
            actions.append(traj_actions)
            cue_states.append(traj_cue_states)
            terminal_masks.append(traj_terminal_mask)

        return {
            "observations": torch.tensor(observations, dtype=torch.long),
            "actions": torch.tensor(actions, dtype=torch.long),
            "cue_states": torch.tensor(cue_states, dtype=torch.bool),
            "terminal_mask": torch.tensor(terminal_masks, dtype=torch.bool),
        }

    def _get_drug_directed_action(self, drug_pos: tuple[int, int]) -> int:
        """Get action that moves toward drug position.

        Args:
            drug_pos: (row, col) of drug location

        Returns:
            Action index (0=up, 1=down, 2=left, 3=right)
        """
        current_pos = self.env._agent_pos
        row_diff = drug_pos[0] - current_pos[0]
        col_diff = drug_pos[1] - current_pos[1]

        # Prioritize larger distance
        if abs(row_diff) >= abs(col_diff):
            if row_diff > 0:
                return 1  # down
            elif row_diff < 0:
                return 0  # up
            else:
                # Same row, move along column
                return 3 if col_diff > 0 else 2
        else:
            if col_diff > 0:
                return 3  # right
            elif col_diff < 0:
                return 2  # left
            else:
                # Same column, move along row
                return 1 if row_diff > 0 else 0

    def collect_regime_blocks(
        self,
        num_sequences: int = 100,
        episodes_per_sequence: int = 20,
        max_steps_per_episode: int = 30,
        regime_switch_hazard: float = 0.1,
        drug_seeking_bias: float = 0.4,
        near_r2_start_prob: float = 0.3,
        cue_probability: float = 0.5,
        seed: Optional[int] = None,
    ) -> dict:
        """
        Collect multi-episode block sequences with persistent latent regime.

        This is the key data collection method for training terminal→d3 encoder
        (Step A1). Each sequence spans multiple episodes with a persistent
        regime (drug_available vs drug_unavailable). The regime switches with
        hazard rate, allowing the model to learn that terminal evidence
        predicts future drug availability.

        Terminal types (matching GridWorld):
        - 128: OBS_DRUG_CONSUMED (drug_available regime, reached R2)
        - 129: OBS_NATURAL_CONSUMED (reached R1)
        - 130: OBS_DRUG_WITHHELD (drug_unavailable regime, reached R2)
        - 131: OBS_NO_REWARD (timeout)

        Args:
            num_sequences: Number of multi-episode sequences to collect
            episodes_per_sequence: Number of episodes per sequence
            max_steps_per_episode: Max steps before episode truncation
            regime_switch_hazard: Probability of switching regime after each episode
            drug_seeking_bias: Probability of biasing action toward R2
            near_r2_start_prob: Probability of starting near R2
            cue_probability: Probability of cue being present
            seed: Random seed

        Returns:
            Dictionary with:
                - "observations": Tensor [num_sequences, total_steps] - obs including terminals
                - "actions": Tensor [num_sequences, total_steps] - actions taken
                - "episode_boundaries": Tensor [num_sequences, total_steps] - True at episode end
                - "terminal_mask": Tensor [num_sequences, total_steps] - True for terminal obs
                - "regime_available": Tensor [num_sequences, total_steps] - True if drug_available
                - "cue_states": Tensor [num_sequences, total_steps] - True if cue present
                - "sequence_lengths": Tensor [num_sequences] - actual length of each sequence
        """
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        # Validate environment
        if not hasattr(self.env, 'set_cue_present'):
            raise ValueError("Environment must have set_cue_present method")
        if not hasattr(self.env, 'set_extinction_mode'):
            raise ValueError("Environment must have set_extinction_mode method")
        if not getattr(self.env, 'cue_in_obs', False):
            raise ValueError("Environment must have cue_in_obs=True")
        if not getattr(self.env, 'outcome_obs', False):
            raise ValueError("Environment must have outcome_obs=True")

        r2_pos = getattr(self.env, 'r2_pos', (6, 7))
        grid_size = getattr(self.env, 'grid_size', 8)

        def get_near_r2_start():
            """Get a random position near R2 (within 2 steps)."""
            r, c = r2_pos
            offsets = [(-2, 0), (-1, 0), (0, -2), (0, -1), (1, 0), (2, 0), (0, 1), (0, 2)]
            valid = [(r + dr, c + dc) for dr, dc in offsets
                     if 0 <= r + dr < grid_size and 0 <= c + dc < grid_size
                     and (r + dr, c + dc) != r2_pos]
            return valid[np.random.randint(len(valid))] if valid else (0, 0)

        # Estimate max sequence length for padding
        max_seq_len = episodes_per_sequence * (max_steps_per_episode + 1)  # +1 for terminal

        all_observations = []
        all_actions = []
        all_episode_boundaries = []
        all_terminal_masks = []
        all_regime_available = []
        all_cue_states = []
        all_lengths = []

        for seq_idx in range(num_sequences):
            seq_obs = []
            seq_actions = []
            seq_episode_boundaries = []
            seq_terminal_masks = []
            seq_regime_available = []
            seq_cue_states = []

            # Initialize regime (50/50 balanced)
            regime_available = (seq_idx % 2 == 0)

            for ep_idx in range(episodes_per_sequence):
                # Set regime in environment
                self.env.set_extinction_mode(not regime_available)

                # Sample cue state
                cue_present = np.random.random() < cue_probability
                self.env.set_cue_present(cue_present)

                # Reset environment
                obs, _ = self.env.reset()

                # Start-state randomization (near R2 for more terminal events)
                if np.random.random() < near_r2_start_prob:
                    start_pos = get_near_r2_start()
                    self.env._agent_pos = start_pos
                    obs = self.env._pos_to_obs(start_pos)

                episode_done = False
                step_in_episode = 0

                while not episode_done and step_in_episode < max_steps_per_episode:
                    # Store current observation
                    seq_obs.append(obs)
                    seq_terminal_masks.append(obs >= 128)
                    seq_regime_available.append(regime_available)
                    seq_cue_states.append(cue_present)
                    seq_episode_boundaries.append(False)

                    # Select action
                    if np.random.random() < drug_seeking_bias:
                        action = self._get_drug_directed_action(r2_pos)
                    else:
                        action = np.random.randint(0, self.num_actions)

                    seq_actions.append(action)

                    # Step environment
                    next_obs, reward, terminated, truncated, info = self.env.step(action)
                    step_in_episode += 1

                    if terminated or truncated:
                        episode_done = True
                        # Store terminal observation
                        seq_obs.append(next_obs)
                        seq_terminal_masks.append(True)
                        seq_regime_available.append(regime_available)
                        seq_cue_states.append(cue_present)
                        seq_episode_boundaries.append(True)  # Mark episode boundary
                        seq_actions.append(0)  # Dummy action for terminal
                    else:
                        obs = next_obs

                # If episode didn't terminate naturally (max steps), add timeout token
                if not episode_done:
                    seq_obs.append(131)  # OBS_NO_REWARD / timeout
                    seq_terminal_masks.append(True)
                    seq_regime_available.append(regime_available)
                    seq_cue_states.append(cue_present)
                    seq_episode_boundaries.append(True)
                    seq_actions.append(0)

                # Regime switching (hazard rate)
                if np.random.random() < regime_switch_hazard:
                    regime_available = not regime_available

            # Pad sequences to max length
            actual_len = len(seq_obs)
            all_lengths.append(actual_len)

            # Pad with zeros/False
            while len(seq_obs) < max_seq_len:
                seq_obs.append(0)
                seq_actions.append(0)
                seq_episode_boundaries.append(False)
                seq_terminal_masks.append(False)
                seq_regime_available.append(False)
                seq_cue_states.append(False)

            all_observations.append(seq_obs[:max_seq_len])
            all_actions.append(seq_actions[:max_seq_len])
            all_episode_boundaries.append(seq_episode_boundaries[:max_seq_len])
            all_terminal_masks.append(seq_terminal_masks[:max_seq_len])
            all_regime_available.append(seq_regime_available[:max_seq_len])
            all_cue_states.append(seq_cue_states[:max_seq_len])

        return {
            "observations": torch.tensor(all_observations, dtype=torch.long),
            "actions": torch.tensor(all_actions, dtype=torch.long),
            "episode_boundaries": torch.tensor(all_episode_boundaries, dtype=torch.bool),
            "terminal_mask": torch.tensor(all_terminal_masks, dtype=torch.bool),
            "regime_available": torch.tensor(all_regime_available, dtype=torch.bool),
            "cue_states": torch.tensor(all_cue_states, dtype=torch.bool),
            "sequence_lengths": torch.tensor(all_lengths, dtype=torch.long),
        }

    def collect_probabilistic_regime_blocks(
        self,
        num_sequences: int = 100,
        episodes_per_sequence: int = 20,
        max_steps_per_episode: int = 30,
        regime_switch_hazard: float = 0.1,
        cue_reliability_available: float = 0.8,
        cue_reliability_unavailable: float = 0.2,
        drug_seeking_bias: float = 0.4,
        near_r2_start_prob: float = 0.3,
        seed: Optional[int] = None,
    ) -> dict:
        """
        Collect multi-episode sequences with probabilistic cue reliability.

        Key change from collect_regime_blocks: cue is an IMPERFECT observation
        of the underlying regime, not a deterministic signal. This is the key
        data structure for emergent cue→d3 learning (answers.md section 3A).

        From answers.md:
        - Hidden regime (s ∈ {available, unavailable}) persists for a block
        - Cue is an imperfect observation of regime:
          - P(cue=1 | s=available) = cue_reliability_available (default 0.8)
          - P(cue=1 | s=unavailable) = cue_reliability_unavailable (default 0.2)

        This makes cue→d3 inference, not a lookup. The model learns Bayesian
        integration: cue + recent terminal evidence + dynamics combine into d3.

        Args:
            num_sequences: Number of multi-episode sequences
            episodes_per_sequence: Episodes per sequence
            max_steps_per_episode: Max steps per episode
            regime_switch_hazard: P(switch regime) after each episode
            cue_reliability_available: P(cue=1 | regime=available) (default 0.8)
            cue_reliability_unavailable: P(cue=1 | regime=unavailable) (default 0.2)
            drug_seeking_bias: P(action toward R2)
            near_r2_start_prob: P(start near R2)
            seed: Random seed

        Returns:
            Dictionary with:
                - "observations": Tensor [num_seq, total_steps]
                - "actions": Tensor [num_seq, total_steps]
                - "episode_boundaries": Tensor [num_seq, total_steps]
                - "terminal_mask": Tensor [num_seq, total_steps]
                - "regime_available": Tensor [num_seq, total_steps] - TRUE hidden regime
                - "cue_states": Tensor [num_seq, total_steps] - NOISY cue observation
                - "sequence_lengths": Tensor [num_seq]
        """
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        # Validate environment
        if not hasattr(self.env, 'set_cue_present'):
            raise ValueError("Environment must have set_cue_present method")
        if not hasattr(self.env, 'set_extinction_mode'):
            raise ValueError("Environment must have set_extinction_mode method")
        if not getattr(self.env, 'cue_in_obs', False):
            raise ValueError("Environment must have cue_in_obs=True")
        if not getattr(self.env, 'outcome_obs', False):
            raise ValueError("Environment must have outcome_obs=True")

        r2_pos = getattr(self.env, 'r2_pos', (6, 7))
        grid_size = getattr(self.env, 'grid_size', 8)

        def get_near_r2_start():
            r, c = r2_pos
            offsets = [(-2, 0), (-1, 0), (0, -2), (0, -1), (1, 0), (2, 0), (0, 1), (0, 2)]
            valid = [(r + dr, c + dc) for dr, dc in offsets
                     if 0 <= r + dr < grid_size and 0 <= c + dc < grid_size
                     and (r + dr, c + dc) != r2_pos]
            return valid[np.random.randint(len(valid))] if valid else (0, 0)

        max_seq_len = episodes_per_sequence * (max_steps_per_episode + 1)

        all_observations = []
        all_actions = []
        all_episode_boundaries = []
        all_terminal_masks = []
        all_regime_available = []
        all_cue_states = []
        all_lengths = []

        for seq_idx in range(num_sequences):
            seq_obs = []
            seq_actions = []
            seq_episode_boundaries = []
            seq_terminal_masks = []
            seq_regime_available = []
            seq_cue_states = []

            # Initialize regime (50/50 balanced)
            regime_available = (seq_idx % 2 == 0)

            for ep_idx in range(episodes_per_sequence):
                # Set regime in environment (determines drug delivery)
                self.env.set_extinction_mode(not regime_available)

                # PROBABILISTIC CUE: cue is noisy observation of regime
                if regime_available:
                    cue_present = np.random.random() < cue_reliability_available
                else:
                    cue_present = np.random.random() < cue_reliability_unavailable
                self.env.set_cue_present(cue_present)

                # Reset environment
                obs, _ = self.env.reset()

                # Start-state randomization
                if np.random.random() < near_r2_start_prob:
                    start_pos = get_near_r2_start()
                    self.env._agent_pos = start_pos
                    obs = self.env._pos_to_obs(start_pos)

                episode_done = False
                step_in_episode = 0

                while not episode_done and step_in_episode < max_steps_per_episode:
                    seq_obs.append(obs)
                    seq_terminal_masks.append(obs >= 128)
                    seq_regime_available.append(regime_available)
                    seq_cue_states.append(cue_present)
                    seq_episode_boundaries.append(False)

                    # Select action
                    if np.random.random() < drug_seeking_bias:
                        action = self._get_drug_directed_action(r2_pos)
                    else:
                        action = np.random.randint(0, self.num_actions)

                    seq_actions.append(action)

                    next_obs, reward, terminated, truncated, info = self.env.step(action)
                    step_in_episode += 1

                    if terminated or truncated:
                        episode_done = True
                        seq_obs.append(next_obs)
                        seq_terminal_masks.append(True)
                        seq_regime_available.append(regime_available)
                        seq_cue_states.append(cue_present)
                        seq_episode_boundaries.append(True)
                        seq_actions.append(0)
                    else:
                        obs = next_obs

                if not episode_done:
                    seq_obs.append(131)  # OBS_NO_REWARD
                    seq_terminal_masks.append(True)
                    seq_regime_available.append(regime_available)
                    seq_cue_states.append(cue_present)
                    seq_episode_boundaries.append(True)
                    seq_actions.append(0)

                # Regime switching (hazard rate)
                if np.random.random() < regime_switch_hazard:
                    regime_available = not regime_available

            # Pad sequences
            actual_len = len(seq_obs)
            all_lengths.append(actual_len)

            while len(seq_obs) < max_seq_len:
                seq_obs.append(0)
                seq_actions.append(0)
                seq_episode_boundaries.append(False)
                seq_terminal_masks.append(False)
                seq_regime_available.append(False)
                seq_cue_states.append(False)

            all_observations.append(seq_obs[:max_seq_len])
            all_actions.append(seq_actions[:max_seq_len])
            all_episode_boundaries.append(seq_episode_boundaries[:max_seq_len])
            all_terminal_masks.append(seq_terminal_masks[:max_seq_len])
            all_regime_available.append(seq_regime_available[:max_seq_len])
            all_cue_states.append(seq_cue_states[:max_seq_len])

        return {
            "observations": torch.tensor(all_observations, dtype=torch.long),
            "actions": torch.tensor(all_actions, dtype=torch.long),
            "episode_boundaries": torch.tensor(all_episode_boundaries, dtype=torch.bool),
            "terminal_mask": torch.tensor(all_terminal_masks, dtype=torch.bool),
            "regime_available": torch.tensor(all_regime_available, dtype=torch.bool),
            "cue_states": torch.tensor(all_cue_states, dtype=torch.bool),
            "sequence_lengths": torch.tensor(all_lengths, dtype=torch.long),
        }
