"""
Test measures for trained agents.
Author: patrick.mccarthy@dpag.ox.ac.uk

Two-step task (TwoStepTask):
    evaluate_two_step(agent, task)  run frozen-weight test sessions; returns measures and trials
    trial_table(steps)              one row per completed trial from training.run_episode's output
    stay_measures(trials)           stay probabilities, reward effect and model-based index
    stay_regression(trials)         logistic regression of staying on the previous trial's events
TwoAFC:
    evaluate_2afc(agent, task)      run frozen-weight test sessions; returns measures and trials
    inference_trials(trials)        the inference signature after each reversal
Any task:
    updates_to_learn(history, level)  first training update at which smoothed reward passes level
    saturation(checkpoints, level)    when test reward stops improving, from tests during training
"""

import numpy as np
import pandas as pd

from .tasks import TwoAFC, TwoArmedBandit, TwoStepTask
from .training import run_episode

# Names used in older results, and what they're called now
LEGACY_NAMES = {"transition_outcome": "mb_index"}

STAY_CONDITIONS = {  # column name: (previous trial common?, previous trial rewarded?)
    "stay_common_rewarded": (True, True),
    "stay_rare_rewarded": (False, True),
    "stay_common_unrewarded": (True, False),
    "stay_rare_unrewarded": (False, False),
}
TRIAL_COLUMNS = ["trial", "block", "correct_action", "choice", "common", "second_step", "rewarded"]


# ---------------------------------------------------------------------- two-step task

def trial_table(steps):
    """One row per completed trial from run_episode's step table.

    run_episode logs the env's info from before each action, so on the step where the agent
    pokes the lit second-step port the row already holds the trial's block, choice and
    transition; that step's reward is the trial's outcome.
    """
    port = steps.obs.str.removesuffix("-ACTIVE")
    pokes = steps[steps.obs.str.endswith("-ACTIVE") & (steps.action == port)].copy()
    pokes["rewarded"] = pokes.reward > 0
    pokes["common"] = pokes.common.astype(bool)
    return pokes[TRIAL_COLUMNS].reset_index(drop=True)


def stay_measures(trials):
    """Stay probabilities after each trial type, and the reward and interaction effects.

    `trials` must have an "episode" column; pairs of trials never span two episodes.
        stay_*              P(repeat the choice) after common/rare x rewarded/unrewarded trials
        reward_effect       P(stay | rewarded) - P(stay | unrewarded): any reward sensitivity
        mb_index            model-based index, (stay_CR - stay_RR) - (stay_CU - stay_RU): the
                            interaction of transition and outcome in the raw stay probabilities
                            (Daw et al. 2011). High for model-based or inference strategies,
                            near 0 for pure model-free ones. (Called transition_outcome in
                            results from before 25/11/26.)
    """
    prev = trials.groupby("episode").shift(1)
    pairs = trials.assign(prev_choice=prev.choice, prev_common=prev.common,
                          prev_rewarded=prev.rewarded).dropna(subset=["prev_choice"])
    stay = pairs.choice == pairs.prev_choice
    out = {name: float(stay[(pairs.prev_common == c) & (pairs.prev_rewarded == r)].mean())
           for name, (c, r) in STAY_CONDITIONS.items()}
    out["reward_effect"] = float(stay[pairs.prev_rewarded == True].mean()
                                 - stay[pairs.prev_rewarded == False].mean())
    out["mb_index"] = ((out["stay_common_rewarded"] - out["stay_rare_rewarded"])
                       - (out["stay_common_unrewarded"] - out["stay_rare_unrewarded"]))
    return out


def evaluate_two_step(agent, task, n_episodes=20, n_steps=1500, seed=10_000, n_trials=None):
    """Run the agent as it is (RNN weights frozen) on long test sessions of the two-step task.

    `agent` is an agent, or a function that builds one for the test environment (the strategy
    baselines read the task structure from the environment they act in). `task` holds the
    TwoStepTask arguments; each test session lasts n_steps, or ends after n_trials completed
    trials if that is set (the task's own n_trials limit is ignored).
    Returns a dict of measures and a table of every test trial:
        test_reward           rewards per completed trial (random choices: 0.5)
        test_correct          fraction of choices that commonly lead to the good port
        test_steps_per_trial  3 is the minimum; more means invalid pokes
        test_trials           completed trials per test session
        and the stay measures (see stay_measures). An agent that completes no trials (it only
        makes invalid pokes) gets NaN for every measure except test_trials = 0.
    """
    env = TwoStepTask(**{**task, "n_steps": n_steps, "n_trials": n_trials})
    if callable(agent):
        agent = agent(env)
    sessions, n_steps_taken = [], 0
    for episode in range(n_episodes):
        steps = run_episode(agent, env, seed=seed + episode)
        n_steps_taken += len(steps)
        trials = trial_table(steps)
        trials["episode"] = episode
        sessions.append(trials)
    trials = pd.concat(sessions, ignore_index=True)
    trials["correct"] = trials.choice == trials.correct_action
    graded = trials.block != "NEUTRAL"  # no correct choice in neutral blocks
    n_trials = len(trials)  # completed trials, all sessions
    measures = {
        "test_reward": float(trials.rewarded.mean()) if n_trials else np.nan,
        "test_correct": float(trials.correct[graded].mean()) if n_trials else np.nan,
        "test_steps_per_trial": n_steps_taken / n_trials if n_trials else np.nan,
        "test_trials": n_trials / n_episodes,
        **(stay_measures(trials) if n_trials else
           {name: np.nan for name in [*STAY_CONDITIONS, "reward_effect", "mb_index"]}),
    }
    return measures, trials


REGRESSORS = ["correct", "bias", "outcome", "transition", "transition_x_outcome"]


def stay_regression(trials):
    """Logistic regression of staying on the previous trial's events, as in Blanco-Pozo et al.
    (2024), Fig. 1e:  stay ~ correct + bias + outcome + transition + transition x outcome.

    Fitted to one agent's trials (fixed effects; the paper fits all mice together as a mixed-
    effects model, so compare the spread across seeds rather than single fits). `trials` must
    have an "episode" column; pairs of trials never span two episodes. Predictors describe the
    previous trial, coded +0.5 / -0.5 (sum-to-zero):
        correct      its choice was correct (+) or incorrect (-); 0 in a neutral block
        bias         its choice was LEFT (+) or RIGHT (-)
        outcome      it was rewarded (+) or not (-)
        transition   its transition was common (+) or rare (-)
        transition_x_outcome  common and rewarded, or rare and unrewarded (+); otherwise (-)
    Returns the coefficients (log-odds of staying) as reg_<predictor>, plus reg_intercept, or
    NaNs if there's nothing to fit (fewer than 20 trial pairs, or the agent always stays or
    always switches). The fit has a very weak ridge penalty (strength 1, against the log-
    likelihood summed over hundreds or thousands of trials), so well-determined fits are
    essentially unchanged, while agents whose staying is (almost) fully determined by one
    predictor still get finite, large coefficients instead of none.
    """
    from sklearn.linear_model import LogisticRegression

    prev = trials.groupby("episode").shift(1)
    keep = prev.choice.notna().to_numpy()
    prev, now = prev[keep], trials[keep]
    plus = lambda condition: np.where(condition, 0.5, -0.5)
    X = pd.DataFrame({
        "correct": np.where(prev.block == "NEUTRAL", 0.0, plus(prev.choice == prev.correct_action)),
        "bias": plus(prev.choice == "LEFT"),
        "outcome": plus(prev.rewarded.astype(bool)),
        "transition": plus(prev.common.astype(bool)),
    })
    X["transition_x_outcome"] = plus(X.outcome * X.transition > 0)
    stay = (now.choice.to_numpy() == prev.choice.to_numpy()).astype(float)
    nan = {f"reg_{k}": np.nan for k in ["intercept", *REGRESSORS]}
    if len(stay) < 20 or stay.min() == stay.max():
        return nan
    fit = LogisticRegression(C=1.0, max_iter=1000).fit(X.to_numpy(), stay)
    return {"reg_intercept": float(fit.intercept_[0]),
            **{f"reg_{k}": float(v) for k, v in zip(X.columns, fit.coef_[0])}}


# ---------------------------------------------------------------------- TwoAFC

def inference_trials(trials):
    """Inference signature: after a reversal, once the agent has met it on one stimulus, is its
    first choice for the *other* stimulus correct? (True/False per reversal)

    An agent that infers the rule switches both stimuli after one error (Bayes: ~1.0). One that
    learns each stimulus separately keeps the old answer (Q-learning: low).
    """
    results = []
    for i in range(1, len(trials)):
        if trials.rule[i] == trials.rule[i - 1]:
            continue  # no reversal before trial i
        for j in range(i + 1, min(i + 15, len(trials))):
            if trials.rule[j] != trials.rule[i]:
                break  # another reversal came first
            if trials.stimulus[j] != trials.stimulus[i]:
                results.append(trials.action[j] == trials.correct_action[j])
                break
    return results


def evaluate_2afc(agent, task, n_episodes=20, n_trials=500, seed=10_000):
    """Run the agent as it is (RNN weights frozen) on long test sessions of the TwoAFC task.

    `agent` is an agent, or a function that builds one for the test environment. `task` holds
    the TwoAFC arguments; each test session is a fresh session of n_trials trials.
    Returns a dict of measures and a table of every test trial (one row per choice):
        test_reward     rewards per trial (random choices: 0.5 x p_reward)
        test_correct    fraction of correct choices
        test_inference  the inference signature (see inference_trials)
    """
    env = TwoAFC(**{**task, "n_trials": n_trials, "continuous": False})
    if callable(agent):
        agent = agent(env)
    sessions = []
    for episode in range(n_episodes):
        steps = run_episode(agent, env, seed=seed + episode)
        trials = steps[steps.phase == "STIM"].reset_index(drop=True)
        trials = trials[["trial", "stimulus", "rule", "action", "correct_action", "reward"]].copy()
        trials["correct"] = trials.action == trials.correct_action
        trials["episode"] = episode
        sessions.append(trials)
    inferred = [x for t in sessions for x in inference_trials(t)]
    trials = pd.concat(sessions, ignore_index=True)
    measures = {"test_reward": float(trials.reward.mean()),
                "test_correct": float(trials.correct.mean()),
                "test_inference": float(np.mean(inferred)) if inferred else np.nan}
    return measures, trials


# ---------------------------------------------------------------------- two-armed bandit

def evaluate_bandit(agent, task, n_episodes=300, n_trials=100, seed=10_000):
    """Run the agent as it is (RNN weights frozen) on test sessions of the TwoArmedBandit.

    `agent` is an agent, or a function that builds one for the test environment. `task` holds
    the TwoArmedBandit arguments; each test session is a new bandit of n_trials trials.
    Returns a dict of measures and a table of every test trial (one row per choice):
        test_reward       rewards per trial (random choices: 0.5)
        test_correct      fraction of choices of the better arm
        test_correct_late the same over the second half of each session (after exploring)
        test_regret       cumulative regret per session, as in Wang et al. (2016): the summed
                          difference between the better arm's reward probability and the
                          chosen arm's
        test_win_stay     P(same arm as on the previous trial | previous trial rewarded)
        test_lose_shift   P(other arm | previous trial unrewarded)
    and, if the arms swap within sessions (block_len or p_reversal):
        test_correct_after_reversal  P(correct) over the first 10 trials after a swap (the
                                     ideal observer, which knows the arms are linked, ~0.63 with
                                     arms 0.8/0.2 in blocks of 20-39; Q-learning with independent
                                     values ~0.38, below chance, as it keeps choosing the old arm)
    The trial table then also has trials_since_reversal (0 on a swap's first trial; NaN before
    the session's first swap).
    """
    env = TwoArmedBandit(**{**task, "n_trials": n_trials, "continuous": False})
    if callable(agent):
        agent = agent(env)
    sessions = []
    for episode in range(n_episodes):
        steps = run_episode(agent, env, seed=seed + episode)
        trials = steps[steps.phase == "STIM"].reset_index(drop=True)
        trials = trials[["trial", "rule", "p_left", "action", "correct_action", "reward"]].copy()
        trials["correct"] = trials.action == trials.correct_action
        p_chosen = np.where(trials.action == "LEFT", trials.p_left, 1 - trials.p_left)
        trials["regret"] = np.maximum(trials.p_left, 1 - trials.p_left) - p_chosen
        trials["episode"] = episode
        sessions.append(trials)
    trials = pd.concat(sessions, ignore_index=True)
    late = trials.trial >= n_trials // 2
    measures = {"test_reward": float(trials.reward.mean()),
                "test_correct": float(trials.correct.mean()),
                "test_correct_late": float(trials.correct[late].mean()),
                "test_regret": float(trials.groupby("episode").regret.sum().mean())}

    # Win-stay, lose-shift
    session = trials.groupby("episode")
    previous_action, previous_reward = session.action.shift(), session.reward.shift()
    stay = (trials.action == previous_action)[previous_action.notna()]
    rewarded = previous_reward[previous_action.notna()] > 0
    measures["test_win_stay"] = float(stay[rewarded].mean()) if rewarded.any() else np.nan
    measures["test_lose_shift"] = float(1 - stay[~rewarded].mean()) if (~rewarded).any() else np.nan

    # Adapting to swaps of the arms
    if task.get("block_len") is not None or task.get("p_reversal", 0) > 0:
        since = []
        for _, run in session:
            rule = run.rule.to_numpy()
            starts = np.flatnonzero(np.diff(rule)) + 1  # first trial of each new block
            count = np.full(len(rule), np.nan)
            for i, start in enumerate(starts):
                end = starts[i + 1] if i + 1 < len(starts) else len(rule)
                count[start:end] = np.arange(end - start)
            since.append(count)
        trials["trials_since_reversal"] = np.concatenate(since)
        early = trials.trials_since_reversal < 10
        measures["test_correct_after_reversal"] = float(trials.correct[early].mean()) if early.any() else np.nan
    return measures, trials


# ---------------------------------------------------------------------- any task

def updates_to_learn(history, level, window=50):
    """First update at which reward per trial (averaged over `window` updates) passes `level`."""
    smoothed = history.reward_per_trial.rolling(min(window, len(history))).mean()
    above = np.flatnonzero(smoothed.to_numpy() > level)
    return int(above[0]) if len(above) else np.nan


def saturation(checkpoints, level, chance=0.5, fraction=0.95, window=3):
    """When test reward stops improving, from frozen-weight tests at checkpoints during training.

    checkpoints: table with "update" and "test_reward", one row per checkpoint, in order.
    Test rewards are smoothed with a centred moving average over `window` checkpoints.
        plateau_reward      smoothed test reward at the end of training
        updates_to_plateau  first checkpoint at which the smoothed reward reaches
                            chance + fraction x (plateau - chance); NaN if the plateau is below
                            `level` (the network never learned)
        gain_last_quarter   change in smoothed test reward over the last quarter of training;
                            clearly above 0 means it was still improving when training stopped
    """
    curve = checkpoints.sort_values("update")
    updates = curve["update"].to_numpy()
    smoothed = curve.test_reward.rolling(window, center=True, min_periods=1).mean().to_numpy()
    plateau = float(smoothed[-1])
    quarter = np.searchsorted(updates, updates[-1] * 0.75)
    out = {"plateau_reward": plateau,
           "updates_to_plateau": np.nan,
           "gain_last_quarter": float(smoothed[-1] - smoothed[min(quarter, len(smoothed) - 1)])}
    if plateau > level:
        reached = np.flatnonzero(smoothed >= chance + fraction * (plateau - chance))
        out["updates_to_plateau"] = int(updates[reached[0]])
    return out
