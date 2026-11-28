"""
Loss terms for training recurrent agents.
Author: patrick.mccarthy@dpag.ox.ac.uk

Every term is something to minimise. A variant chooses which terms to use and how much
each counts through a weights dict, e.g. {"actor": 1, "critic": 0.05, "entropy": 0.05, "obs": 1}.

All functions take a batch of whole episodes as [batch, time] tensors:
    obs, next_obs   observation before and after each step (integers)
    actions         action taken at each step (integers)
    rewards         reward returned for each action
    mask            1 where the action counts (stimulus steps), 0 where it is ignored
    valid           1 for real steps, 0 for padding after an episode has ended (episodes in a
                    batch can have different lengths); padding is left out of every term
and, per episode ([batch]):
    final_value     the value estimate of the state after the episode's last step
    truncated       True if the episode was cut off rather than ended by the task
"""

import torch
import torch.nn.functional as F


def discounted_returns(rewards, gamma, valid=None, final_value=None):
    """Sum of discounted future rewards from each step to the end of the episode.

    final_value (bootstrapping): the estimated value of what comes after the episode's last
    step, added on as if it were one more reward; None = nothing comes after (the episode ended).
    valid: steps after an episode's end (padding) are skipped, so its returns start from its
    own last step.
    """
    returns = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[:, 0]) if final_value is None else final_value.clone()
    for t in reversed(range(rewards.shape[1])):
        new = rewards[:, t] + gamma * running
        running = new if valid is None else torch.where(valid[:, t].bool(), new, running)
        returns[:, t] = running
    return returns


def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum().clamp(min=1)


def valid_steps(batch):
    """The batch's valid-step mask, or None when every step is valid (then plain means are used)."""
    valid = batch.get("valid")
    return None if valid is None or bool(valid.all()) else valid


def mean_over_valid(x, valid):
    return x.mean() if valid is None else masked_mean(x, valid)


def actor_critic_losses(out, batch, gamma, bootstrap=False):
    """Actor-critic terms, using each step's full discounted return as the target.

    actor:   make actions with better-than-expected returns more likely
    critic:  make the value estimate predict the return
    entropy: negative policy entropy (minimising it keeps the policy exploratory)
    The actor and entropy terms only use steps where the action counts.
    bootstrap: for episodes that were cut off, the returns include the estimated value of the
    state after the last step (batch["final_value"]), since the task would have gone on.
    """
    valid = valid_steps(batch)
    final_value = batch["final_value"] * batch["truncated"] if bootstrap else None
    returns = discounted_returns(batch["rewards"], gamma, batch.get("valid"), final_value)
    advantage = (returns - out["value"]).detach()  # how much better than expected

    log_probs = F.log_softmax(out["logits"], dim=-1)
    log_prob_taken = log_probs.gather(-1, batch["actions"].unsqueeze(-1)).squeeze(-1)
    entropy = -(log_probs.exp() * log_probs).sum(-1)

    return {
        "actor": -masked_mean(log_prob_taken * advantage, batch["mask"]),
        "critic": 0.5 * mean_over_valid((returns - out["value"]) ** 2, valid),
        "entropy": -masked_mean(entropy, batch["mask"]),
    }


def prediction_losses(preds, batch, obs_loss="cross_entropy"):
    """Prediction terms, one per head the model has.

    obs:    for predicting the next observation: cross-entropy, or with obs_loss="mse" the mean
            squared error between the predicted probabilities (softmax) and the one-hot
            observation, averaged over observation types (Keras's mean_squared_error, as used by
            Blanco-Pozo et al. 2024)
    reward: binary cross-entropy for predicting the reward the action earns
    action: cross-entropy for predicting the next action (only where that action counts)
    """
    losses = {}
    valid = valid_steps(batch)
    if "obs" in preds:
        logits = preds["obs"].flatten(0, 1)
        target = batch["next_obs"].flatten()
        if obs_loss == "cross_entropy":
            per_step = F.cross_entropy(logits, target, reduction="none")
        elif obs_loss == "mse":
            onehot = F.one_hot(target, logits.shape[-1]).float()
            per_step = ((F.softmax(logits, -1) - onehot) ** 2).mean(-1)
        else:
            raise ValueError(f'obs_loss must be "cross_entropy" or "mse", not {obs_loss!r}')
        losses["obs"] = per_step.mean() if valid is None else masked_mean(per_step, valid.flatten())
    if "reward" in preds:
        if valid is None:
            losses["reward"] = F.binary_cross_entropy_with_logits(
                preds["reward"].squeeze(-1), batch["rewards"]
            )
        else:
            bce = F.binary_cross_entropy_with_logits(preds["reward"].squeeze(-1), batch["rewards"],
                                                     reduction="none")
            losses["reward"] = masked_mean(bce, valid)
    if "action" in preds:
        # Step t predicts a_{t+1}, so the last step has no target
        logits = preds["action"][:, :-1]
        target = batch["actions"][:, 1:]
        ce = F.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction="none")
        losses["action"] = masked_mean(ce, batch["mask"][:, 1:].flatten())
    return losses


def weighted_total(terms, weights):
    """Weighted sum of the loss terms named in `weights` (a weight of 0 switches a term off)."""
    total = 0.0
    for name, w in weights.items():
        if w:
            total = total + w * terms[name]
    return total
