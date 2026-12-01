"""
Environments for cognitive tasks.
Author: patrick.mccarthy@dpag.ox.ac.uk
"""

import gymnasium as gym
import numpy as np

phases = {"STIM": 0, "OUTCOME": 1}

class TwoAFC(gym.Env):
    """Two-alternative forced choice task with an optional reversal of the stimulus-action rule.

    Each trial has two timesteps:
        1. STIM:    a stimulus (STIM1 or STIM2) is shown and the agent turns LEFT or RIGHT.
                    The reward for that choice is returned on this same step.
        2. OUTCOME: an outcome marker is shown; any action ends the trial.

    By default reward information reaches the agent only through a previous-reward input (added
    by the agent), not through the observation: the outcome marker is the same either way. With
    reward_obs=True the outcome is observed instead, as REWARD or NO-REWARD (like the two-step
    task's outcome observations), so predicting the next observation means predicting reward.
    Observations are integers; agents convert them to one-hot.

    By default an episode is a whole session of n_trials trials, and it ends (terminated) after
    the last one. With continuous=True an episode is instead a chunk of a longer session: its end
    is reported as truncated (the task would go on), and reset(options={"continue": True})
    carries on the same session (rule, stimulus ratio and trial count) for the next episode.
    """

    def __init__(self, n_trials=100, rule=None, p_reversal=0.0, p_reward=1.0, p_stim1=0.5,
                 continuous=False, p_reward_wrong=0.0, block_len=None, reward_obs=False):
        """
        Args:
            n_trials (int): Number of trials per episode (one episode = one session).
            rule (int or None): Starting rule (0 or 1). None samples a random rule each episode,
                which meta-learning needs so the network can't just memorise one mapping.
            p_reversal (float): Probability that the rule reverses at the end of each trial.
            p_reward (float): Probability that a correct choice is rewarded. Below 1, an
                omission is ambiguous: bad luck or a reversal.
            p_stim1 (float or tuple): Probability that STIM1 is shown on a trial (STIM2 otherwise).
                A (low, high) tuple samples a new value uniformly at the start of each episode.
            continuous (bool): Episodes are chunks of a continuing session (see above).
            p_reward_wrong (float): Probability that an incorrect choice is rewarded (default
                never; 1 - p_reward makes the two choices mirror each other, like the good and
                bad ports of the two-step task).
            block_len (tuple or None): (low, high) - the rule reverses after a number of trials
                drawn uniformly from low to high inclusive, as in the two-step task. Used
                instead of p_reversal.
            reward_obs (bool): Observe the outcome as REWARD or NO-REWARD (see above).
        """
        super().__init__()

        # Labels for actions and observations (index = integer value used by the spaces)
        if block_len is not None and p_reversal > 0:
            raise ValueError("use either block_len or p_reversal, not both")
        self.ACTIONS = ["LEFT", "RIGHT"]
        self.OUTCOME_OBS = ["REWARD", "NO-REWARD"] if reward_obs else ["OUTCOME"]
        self.OBSERVATIONS = ["STIM1", "STIM2", *self.OUTCOME_OBS]
        # Observations on which the agent's action is ignored (agents read this)
        self.ACTION_IGNORED_OBS = list(self.OUTCOME_OBS)

        # Each rule maps a stimulus to its rewarded action. Rule 1 is the reversal of rule 0.
        self.RULES = {
            0: {"STIM1": "LEFT", "STIM2": "RIGHT"},
            1: {"STIM1": "RIGHT", "STIM2": "LEFT"},
        }

        # Spaces: integer actions and observations, indexing the label lists above
        self.action_space = gym.spaces.Discrete(len(self.ACTIONS))
        self.observation_space = gym.spaces.Discrete(len(self.OBSERVATIONS))

        # Task parameters
        self.n_trials = n_trials
        self.initial_rule = rule
        self.p_reversal = p_reversal
        self.p_reward = p_reward
        self.p_stim1_setting = p_stim1
        self.continuous = continuous
        self.p_reward_wrong = p_reward_wrong
        self.block_len = block_len
        self.reward_obs = reward_obs

    #---------------------- gym.Env interface --------------------------------------
    def reset(self, seed=None, options=None):
        """Start a new episode (session): sample its rule and stimulus ratio, then the first trial.

        With options={"continue": True}, start a new episode of the current session instead: the
        next trial begins and only the episode's trial count restarts (the seed is ignored).
        """
        if options and options.get("continue"):
            if not hasattr(self, "rule"):
                raise RuntimeError("no session to continue: call reset() without options first")
            self.episode_trials = 0
            self._new_trial()
            return self.observation, self._info()

        super().reset(seed=seed)  # seeds self.np_random
        self.trial = 0
        self.episode_trials = 0

        # Starting rule: fixed, or random per episode
        if self.initial_rule is None:
            self.rule = int(self.np_random.integers(2))
        else:
            self.rule = self.initial_rule
        self._new_block_length()

        # Stimulus ratio: fixed, or sampled per episode from a (low, high) range
        if isinstance(self.p_stim1_setting, tuple):
            self.p_stim1 = float(self.np_random.uniform(*self.p_stim1_setting))
        else:
            self.p_stim1 = self.p_stim1_setting

        self._new_trial()
        return self.observation, self._info()

    def step(self, action):
        """Apply one action. Returns (observation, reward, terminated, truncated, info)."""
        action = self.ACTIONS[action]  # integer -> "LEFT" / "RIGHT"
        reward = 0.0
        ended = False

        if self.phase == "STIM":
            # STIM step: score the choice against the stimulus shown; reward is returned now
            self.choice = action
            # (no random draw for a wrong choice that can't be rewarded, as before p_reward_wrong
            # existed, so earlier seeds give the same sessions)
            if action == self.correct_action:
                self.rewarded = bool(self.np_random.random() < self.p_reward)
            else:
                self.rewarded = self.p_reward_wrong > 0 and bool(self.np_random.random() < self.p_reward_wrong)
            reward = float(self.rewarded)
            self.phase = "OUTCOME"  # so the observation returned below is the outcome marker

        else:
            # OUTCOME step: the action is ignored and the trial ends
            self.trial += 1
            self.episode_trials += 1

            # Possible uncued reversal between trials: after a drawn block length, or by chance
            if self.block_len is not None:
                self.trials_left_in_block -= 1
                if self.trials_left_in_block <= 0:
                    self.reverse()
                    self._new_block_length()
            elif self.np_random.random() < self.p_reversal:
                self.reverse()

            # End the episode after n_trials, otherwise start the next trial
            ended = self.episode_trials >= self.n_trials
            if not ended:
                self._new_trial()

        # A session's end is terminated; a chunk of a continuing session is truncated
        terminated, truncated = (False, ended) if self.continuous else (ended, False)
        return self.observation, reward, terminated, truncated, self._info()

    # ----------------------- task logic -------------------------------------------    

    def _new_trial(self):
        """Begin a trial: sample the stimulus and clear the previous trial's choice and outcome."""
        self.phase = "STIM"
        self.stimulus = "STIM1" if self.np_random.random() < self.p_stim1 else "STIM2"
        self.choice = None
        self.rewarded = None

    def _new_block_length(self):
        """With block_len: draw how many trials the current rule lasts."""
        if self.block_len is not None:
            self.trials_left_in_block = int(self.np_random.integers(self.block_len[0], self.block_len[1] + 1))

    def reverse(self):
        """Swap to the other rule (can also be called from outside for scheduled reversals)."""
        self.rule = 1 - self.rule

    def set_p_stim1(self, p_stim1):
        """Set the probability that STIM1 is shown (can be called from outside, like reverse).

        Takes effect from the next trial, since the current trial's stimulus is already drawn.
        Lasts until the end of the episode: reset() restores the value given to the constructor.
        """
        if not 0.0 <= p_stim1 <= 1.0:
            raise ValueError(f"p_stim1 must be between 0 and 1, got {p_stim1}")
        self.p_stim1 = float(p_stim1)

    @property
    def correct_action(self):
        # Derived from the rule and stimulus, so it can never go out of sync after a reversal
        return self.RULES[self.rule][self.stimulus]

    @property
    def observation(self):
        # The stimulus during STIM, the outcome marker during OUTCOME (as an integer)
        if self.phase == "STIM":
            label = self.stimulus
        elif self.reward_obs:
            label = "REWARD" if self.rewarded else "NO-REWARD"
        else:
            label = "OUTCOME"
        return self.OBSERVATIONS.index(label)

    def _info(self):
        # Ground truth for analysis; never shown to the agent
        return {
            "phase": self.phase,
            "stimulus": self.stimulus,
            "rule": self.rule,
            "p_stim1": self.p_stim1,
            "correct_action": self.correct_action,
            "choice": self.choice,
            "rewarded": self.rewarded,
            "trial": self.trial,
        }

class TwoArmedBandit(TwoAFC):
    """Two-armed bandit with dependent arms, as in Wang et al. (2016), "Learning to reinforcement
    learn": LEFT pays out with probability p_left and RIGHT with 1 - p_left, so one draw sets
    both arms, and a good outcome on one arm is evidence about the other.

    Built on the TwoAFC with a single cue, so the agents, training and analysis code work as
    they are. Each trial has two timesteps:
        1. GO:      the trial-start cue (the same on every trial); the agent chooses LEFT or
                    RIGHT, and the reward is returned on this step.
        2. Outcome: REWARD or NO-REWARD is shown (or one OUTCOME marker if reward_obs=False, when
                    reward reaches the agent only through a previous-reward input); any action
                    ends the trial.
    The "rule" of the TwoAFC becomes which arm is better (0: LEFT, 1: RIGHT), and a "correct"
    choice is a choice of the better arm.

    By default each episode is a new bandit (as in Wang et al.: a new p_left per episode, fixed
    for its n_trials trials). Optionally the arms can also swap within a session (p_left ->
    1 - p_left), after blocks of block_len trials or with probability p_reversal per trial,
    which makes it a probabilistic reversal task like those used with mice.
    """

    def __init__(self, n_trials=100, p_left="uniform", continuous=False, p_reversal=0.0,
                 block_len=None, reward_obs=True):
        """
        Args:
            n_trials (int): Number of trials per episode.
            p_left (str, float or list): Probability that LEFT pays out (RIGHT: 1 - p_left),
                drawn at the start of each session: "uniform" draws it from U(0, 1) (Wang et
                al.'s uniform task); a list draws one of its values at random, e.g. [0.1, 0.9]
                (easy), [0.25, 0.75] (medium), [0.4, 0.6] (hard); a number fixes it.
            continuous (bool): Episodes are chunks of one continuing session (see TwoAFC); the
                arms are then drawn only at the start of the session.
            p_reversal, block_len: Swaps of the arms within a session (see TwoAFC); none by
                default.
            reward_obs (bool): Observe the outcome as REWARD or NO-REWARD (see TwoAFC).
        """
        super().__init__(n_trials=n_trials, rule=None, p_reversal=p_reversal, p_reward=0.5,
                         p_stim1=1.0, continuous=continuous, p_reward_wrong=0.5,
                         block_len=block_len, reward_obs=reward_obs)
        if isinstance(p_left, str) and p_left != "uniform":
            raise ValueError(f'p_left must be "uniform", a probability or a list of them, not {p_left!r}')
        values = [] if isinstance(p_left, str) else np.atleast_1d(p_left)
        if any(not 0.0 <= v <= 1.0 for v in values):
            raise ValueError(f"p_left values must be between 0 and 1, got {p_left}")
        self.p_left_setting = p_left
        better = {max(v, 1 - v) for v in values}
        if len(better) == 1:  # the better arm's probability is known before the session starts
            self.set_reward_probabilities(better.pop())

        # One cue instead of two stimuli; the "rule" is which arm is better
        self.OBSERVATIONS = ["GO", *self.OUTCOME_OBS]
        self.observation_space = gym.spaces.Discrete(len(self.OBSERVATIONS))
        self.RULES = {0: {"GO": "LEFT"}, 1: {"GO": "RIGHT"}}

    def reset(self, seed=None, options=None):
        """Start a new session with newly drawn arms (or, with options={"continue": True}, a
        new episode of the current session, keeping its arms)."""
        if options and options.get("continue"):
            return super().reset(seed=seed, options=options)
        super().reset(seed=seed)
        setting = self.p_left_setting
        if isinstance(setting, str):
            p_left = float(self.np_random.uniform())
        elif np.ndim(setting):
            p_left = float(self.np_random.choice(np.asarray(setting, float)))
        else:
            p_left = float(setting)
        self.set_arms(p_left)
        return self.observation, self._info()

    def set_arms(self, p_left):
        """Set the arms' reward probabilities: LEFT p_left, RIGHT 1 - p_left (can be called from
        outside, like reverse(), which swaps them)."""
        self.rule = 0 if p_left >= 0.5 else 1
        self.set_reward_probabilities(max(p_left, 1.0 - p_left))

    def set_reward_probabilities(self, p_better):
        """The better arm (the "correct" choice) pays with p_better, the other with 1 - p_better."""
        self.p_reward = p_better
        self.p_reward_wrong = 1.0 - p_better

    @property
    def p_left(self):
        return self.p_reward if self.rule == 0 else self.p_reward_wrong

    def _new_trial(self):
        """Begin a trial: show the GO cue (no random draw) and clear the previous outcome."""
        self.phase = "STIM"
        self.stimulus = "GO"
        self.choice = None
        self.rewarded = None

    def _info(self):
        return {**super()._info(), "p_left": self.p_left}


class TwoStepTask(gym.Env):
    """Two-step task (Blanco-Pozo et al. 2024), following the authors' network-model version.

    Each trial takes at least three timesteps:
        1. CHOICE:          the agent pokes LEFT or RIGHT. Each choice commonly (p_common) leads
                            to one second-step port and rarely to the other.
        2. UP-/DOWN-ACTIVE: the agent pokes the active port. The reward is drawn from that port's
                            reward probability and returned on this same step.
        3. Outcome:         REWARD-AT-UP, REWARD-AT-DOWN or NO-REWARD is shown; poking CENTER
                            starts the next trial.
    Any other action leaves the state unchanged and earns nothing, so a trial can take more than
    three steps. Sessions start in NO-REWARD (which doubles as the "poke CENTER to start" state).

    Episodes are cut off (truncated) after n_steps steps, or earlier once n_trials trials have
    been completed, if n_trials is set. reset() starts a new session; reset(options={"continue":
    True}) starts a new episode of the same session instead, keeping the block, the transition
    rule, the current state and the trial count, as in Blanco-Pozo et al. (2024), whose
    episodes are 100-trial chunks of one continuous session.

    Two hidden variables (never in the observation):
        transition rule: which port each choice commonly leads to. Fixed in Blanco-Pozo et al.;
            reverse_transitions() swaps it.
        reward block: which second-step port is good ("UP" or "DOWN": p_good there, p_bad at the
            other) or "NEUTRAL" (0.5 at both). This is what the agent has to infer. The block can
            change at the start of a trial, after block_len trials or with probability p_reversal,
            or whenever switch_block() / set_block() is called from outside.
    """

    def __init__(self, n_steps=300, n_trials=None, transition_rule=0, p_common=0.8, block=None,
                 p_good=0.8, p_bad=0.2, p_reversal=0.0, block_len=None, p_neutral=0.0):
        """
        Args:
            n_steps (int): Maximum timesteps per episode (a trained agent needs ~3 per trial).
            n_trials (int or None): End the episode once this many trials have been completed
                (at the outcome of the last one). None: episodes always last n_steps.
            transition_rule (int or None): 0 = LEFT->UP, RIGHT->DOWN commonly; 1 = the reverse.
                None samples one per episode.
            p_common (float): Probability of the common transition.
            block (str or None): Starting reward block, "UP", "DOWN" or "NEUTRAL". None samples
                "UP" or "DOWN" each episode, so the network can't memorise one block.
            p_good, p_bad (float): Reward probabilities at the good and bad port.
            p_reversal (float): Probability that the block switches at the start of each trial
                (block lengths are then geometric, mean 1 / p_reversal).
            block_len (tuple or None): (low, high) - switch after a number of trials drawn
                uniformly from low to high inclusive (the authors' model used 20-39). Used
                instead of p_reversal.
            p_neutral (float): Probability that a switch out of a good-port block goes to a
                NEUTRAL block rather than to the other port. Switches out of NEUTRAL go to UP or
                DOWN at random.
        """
        super().__init__()

        if block_len is not None and p_reversal > 0:
            raise ValueError("use either block_len or p_reversal, not both")

        # Labels for actions and observations (index = integer value used by the spaces)
        self.ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT", "CENTER"]
        self.OBSERVATIONS = ["CHOICE", "UP-ACTIVE", "DOWN-ACTIVE",
                             "REWARD-AT-UP", "REWARD-AT-DOWN", "NO-REWARD"]
        # Observations that end a trial (reached by poking the active port); used to count trials
        self.OUTCOMES = ["REWARD-AT-UP", "REWARD-AT-DOWN", "NO-REWARD"]

        # Transition rules: the port each choice commonly leads to
        self.TRANSITIONS = {
            0: {"LEFT": "UP", "RIGHT": "DOWN"},
            1: {"LEFT": "DOWN", "RIGHT": "UP"},
        }

        # Reward blocks: the reward probability at each port
        self.BLOCKS = {
            "UP": {"UP": p_good, "DOWN": p_bad},
            "DOWN": {"UP": p_bad, "DOWN": p_good},
            "NEUTRAL": {"UP": 0.5, "DOWN": 0.5},
        }

        # Spaces: integer actions and observations, indexing the label lists above
        self.action_space = gym.spaces.Discrete(len(self.ACTIONS))
        self.observation_space = gym.spaces.Discrete(len(self.OBSERVATIONS))

        # Task parameters
        self.n_steps = n_steps
        self.n_trials = n_trials
        self.initial_transition_rule = transition_rule
        self.p_common = p_common
        self.initial_block = block
        self.p_reversal = p_reversal
        self.block_len = block_len
        self.p_neutral = p_neutral

    #---------------------- gym.Env interface --------------------------------------
    def reset(self, seed=None, options=None):
        """Start a new session: sample its transition rule and block, then wait for CENTER.

        With options={"continue": True}, start a new episode of the current session instead:
        only the episode's step and trial counts restart (the seed is ignored).
        """
        if options and options.get("continue"):
            if not hasattr(self, "state"):
                raise RuntimeError("no session to continue: call reset() without options first")
            self.step_n, self.episode_trials = 0, 0
            return self.observation, self._info()

        super().reset(seed=seed)  # seeds self.np_random
        self.step_n, self.episode_trials = 0, 0
        self.trial = -1  # becomes 0 when the first trial is started

        # Transition rule: fixed, or random per episode
        if self.initial_transition_rule is None:
            self.transition_rule = int(self.np_random.integers(2))
        else:
            self.transition_rule = self.initial_transition_rule

        # Reward block: fixed, or a random good port per episode
        if self.initial_block is None:
            self.set_block(str(self.np_random.choice(["UP", "DOWN"])))
        else:
            self.set_block(self.initial_block)

        self.state = "NO-REWARD"
        self._clear_trial()
        return self.observation, self._info()

    def step(self, action):
        """Apply one action. Returns (observation, reward, terminated, truncated, info)."""
        action = self.ACTIONS[action]  # integer -> "UP" / "DOWN" / "LEFT" / "RIGHT" / "CENTER"
        reward = 0.0

        if self.state == "CHOICE":
            # First step: LEFT or RIGHT moves to a second-step port, common or rare
            if action in ("LEFT", "RIGHT"):
                self.choice = action
                self.common = bool(self.np_random.random() < self.p_common)
                common_port = self.TRANSITIONS[self.transition_rule][action]
                self.second_step = common_port if self.common else OTHER_PORT[common_port]
                self.state = f"{self.second_step}-ACTIVE"

        elif self.state in ("UP-ACTIVE", "DOWN-ACTIVE"):
            # Second step: poking the active port draws the reward, returned on this step
            if action == self.second_step:
                self.rewarded = bool(self.np_random.random() < self.reward_probs[action])
                reward = float(self.rewarded)
                self.state = f"REWARD-AT-{action}" if self.rewarded else "NO-REWARD"
                self.episode_trials += 1

        else:
            # Outcome (or episode start): CENTER starts the next trial
            if action == "CENTER":
                self._start_trial()

        # Any action not handled above leaves the state unchanged and earns nothing.
        # Episodes are cut off after n_steps, or n_trials completed trials (truncated, not
        # terminated: the task itself goes on)
        self.step_n += 1
        truncated = self.step_n >= self.n_steps or (
            self.n_trials is not None and self.episode_trials >= self.n_trials)
        return self.observation, reward, False, truncated, self._info()

    # ----------------------- task logic -------------------------------------------

    def _start_trial(self):
        """Begin a trial: possibly switch block (not before the first trial), then show CHOICE."""
        self.trial += 1
        if self.trial > 0:
            if self.block_len is not None:
                self.trials_left_in_block -= 1
                if self.trials_left_in_block <= 0:
                    self.switch_block()
            elif self.np_random.random() < self.p_reversal:
                self.switch_block()
        self.state = "CHOICE"
        self._clear_trial()

    def _clear_trial(self):
        """Forget the previous trial's events (kept until now so they appear in info)."""
        self.choice = None
        self.common = None
        self.second_step = None
        self.rewarded = None

    def set_block(self, block):
        """Start a new reward block (can be called from outside for scheduled switches).

        Takes effect immediately, so call it between trials. Also restarts the block-length
        countdown when block_len is set.
        """
        if block not in self.BLOCKS:
            raise ValueError(f"block must be one of {list(self.BLOCKS)}, got {block}")
        self.block = block
        if self.block_len is not None:
            low, high = self.block_len
            self.trials_left_in_block = int(self.np_random.integers(low, high + 1))

    def switch_block(self):
        """Move to the next block: the other port (or NEUTRAL with p_neutral), or out of NEUTRAL."""
        if self.block == "NEUTRAL":
            self.set_block(str(self.np_random.choice(["UP", "DOWN"])))
        elif self.np_random.random() < self.p_neutral:
            self.set_block("NEUTRAL")
        else:
            self.set_block(OTHER_PORT[self.block])

    def reverse_transitions(self):
        """Swap which port each choice commonly leads to (for tasks with transition reversals)."""
        self.transition_rule = 1 - self.transition_rule

    @property
    def reward_probs(self):
        return self.BLOCKS[self.block]

    @property
    def correct_action(self):
        # The choice that commonly leads to the good port (None in a NEUTRAL block). Derived
        # from the rule and block, so it can never go out of sync after a switch.
        if self.block == "NEUTRAL":
            return None
        for choice, port in self.TRANSITIONS[self.transition_rule].items():
            if port == self.block:
                return choice

    @property
    def phase(self):
        if self.state == "CHOICE":
            return "CHOICE"
        if self.state in ("UP-ACTIVE", "DOWN-ACTIVE"):
            return "SECOND-STEP"
        return "OUTCOME"

    @property
    def observation(self):
        # The task state is fully observable apart from the hidden rule and block
        return self.OBSERVATIONS.index(self.state)

    def _info(self):
        # Ground truth for analysis; never shown to the agent
        return {
            "phase": self.phase,
            "trial": self.trial,
            "transition_rule": self.transition_rule,
            "block": self.block,
            "p_reward_up": self.reward_probs["UP"],
            "p_reward_down": self.reward_probs["DOWN"],
            "correct_action": self.correct_action,
            "choice": self.choice,
            "common": self.common,
            "second_step": self.second_step,
            "rewarded": self.rewarded,
        }


OTHER_PORT = {"UP": "DOWN", "DOWN": "UP"}

class Env:
    """An environment class which models a NxN grid which"""