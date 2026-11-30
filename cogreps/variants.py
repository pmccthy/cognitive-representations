"""
Named network variants.
Author: patrick.mccarthy@dpag.ox.ac.uk

Each variant is a set of settings for RNNAgent, not a class:
    model:   ModelConfig settings (readout, gradient flow, prediction heads)
    weights: how much each loss term counts (terms left out are off)
    inputs:  (optional) which input signals the network gets
    lr:      (optional) the variant's own learning rates, dict(lr=..., lr_bg=...); variants
             without one use the learning rate the training script passes
Add a variant by adding an entry; anything can be overridden when making an agent.

Naming: pfc = the recurrent network; bg = a hidden layer in the readout (64 units unless a
config or `model` argument sets readout_hidden; variants without one set readout_hidden=None);
obs = the bg layer also gets the current observation; nextobs = the RNN is trained to
predict the next observation; e2e = RL gradients reach the RNN (end to end); bp = Blanco-Pozo
et al. (2024) sizes and learning rates. Every RNN sees only its last 30 inputs at each step
(ModelConfig n_back = 30, as in the paper's code) and predicts through an extra RNN step that
gets the action just taken (predict_via = "core"), unless a variant or config sets otherwise:
_bp sets n_back = None (the RNN runs through the whole episode) and _bp_win30 n_back = 30. Without e2e
(or with "readout"), RL trains only the readout, so an RNN with no prediction loss gets no
training at all and keeps its random initial weights.
"""

import copy
import inspect
from dataclasses import MISSING, fields

from .agents import RNNAgent
from .models import ModelConfig

# Reinforcement-learning terms shared by every variant. Wang et al. 2018 used critic = 0.05;
# 0.5 learned the 2AFC reversal task much faster in our tests.
RL = {"actor": 1.0, "critic": 0.5, "entropy": 0.05}

VARIANTS = {
    ## No BG: linear policy and value straight off the RNN
    # RL gradients backpropagated to the RNN, no prediction loss (Wang style)
    "pfc_rl": dict(
        model=dict(readout_hidden=None, detach_readout=False),
        weights=RL,
    ),
    # RL gradients backpropagated to the RNN, next-observation prediction loss
    "pfc_nextobs_rl": dict(
        model=dict(readout_hidden=None, detach_readout=False, predict=("obs",)),
        weights={**RL, "obs": 1.0},
    ),
    # RL gradients not backpropagated to RNN, no prediction loss (RNN stays untrained)
    "pfc_readout_rl": dict(
        model=dict(readout_hidden=None, detach_readout=True),
        weights=RL,
    ),
    # RL gradients not backpropagated to RNN, next-observation prediction loss
    "pfc_nextobs_readout_rl": dict(
        model=dict(readout_hidden=None, detach_readout=True, predict=("obs",)),
        weights={**RL, "obs": 1.0},
    ),

    ## BG with current observation input
    # RL gradients backpropagated to RNN, no prediction loss
    "pfc_bg_obs_e2e_rl": dict(
        model=dict(readout_obs=True),
        weights=RL,
    ),
    # RL gradients backpropagated to RNN, next-observation prediction loss
    "pfc_nextobs_bg_obs_e2e_rl": dict(
        model=dict(readout_obs=True, predict=("obs",)),
        weights={**RL, "obs": 1.0},
    ),
    # RL gradients not backpropagated to RNN, no prediction loss (RNN stays untrained)
    "pfc_bg_obs_rl": dict(
        model=dict(readout_obs=True, detach_readout=True),
        weights=RL,
    ),
    # RL gradients not backpropagated to RNN, next-observation prediction loss (Blanco-Pozo style)
    "pfc_nextobs_bg_obs_rl": dict(
        model=dict(readout_obs=True, detach_readout=True, predict=("obs",)),
        weights={**RL, "obs": 1.0},
    ),

    ## BG without current observation input
    # RL gradients backpropagated to RNN, no prediction loss
    "pfc_bg_e2e_rl": dict(
        model=dict(readout_obs=False),
        weights=RL,
    ),
    # RL gradients backpropagated to RNN, next-observation prediction loss
    "pfc_nextobs_bg_e2e_rl": dict(
        model=dict(readout_obs=False, predict=("obs",)),
        weights={**RL, "obs": 1.0},
    ),
    # RL gradients not backpropagated to RNN, no prediction loss (RNN stays untrained)
    "pfc_bg_rl": dict(
        model=dict(readout_obs=False, detach_readout=True),
        weights=RL,
    ),
    # RL gradients not backpropagated to RNN, next-observation prediction loss
    "pfc_nextobs_bg_rl": dict(
        model=dict(readout_obs=False, detach_readout=True, predict=("obs",)),
        weights={**RL, "obs": 1.0},
    ),

    ## Older variants, kept so earlier jobs still run. pfc_nextobs_bg_obs_rl is the same model;
    # jobs now set sizes, inputs and learning rates in their configs, and n_back = 30 is the
    # default, so new jobs don't need these.
    ## Blanco-Pozo et al. (2024) settings: 16 GRU units, 10 ReLU units, inputs of the
    # observation and previous action only (no previous reward), and separate PFC and BG
    # learning rates (0.01 and 0.05)
    # The RNN runs through the whole episode (n_back = None), carrying its state
    "pfc_nextobs_bg_obs_rl_bp": dict(
        model=dict(hidden_size=16, readout_hidden=10, readout_obs=True, detach_readout=True,
                   predict=("obs",), n_back=None),
        weights={**RL, "obs": 1.0},
        inputs=("obs", "prev_action"),
        lr=dict(lr=0.01, lr_bg=0.05),
    ),

    # The same, with the RNN seeing only the last 30 steps at each step (paper's code: n_back = 30)
    "pfc_nextobs_bg_obs_rl_bp_win30": dict(
        model=dict(hidden_size=16, readout_hidden=10, readout_obs=True, detach_readout=True,
                   predict=("obs",), n_back=30),
        weights={**RL, "obs": 1.0},
        inputs=("obs", "prev_action"),
        lr=dict(lr=0.01, lr_bg=0.05),
    ),

    ## Control: no recurrence. A feedforward network given the current stimulus and an
    # explicit window of the last history_trials trials (set history_trials when making the agent)
    "ff_history": dict(
        model=dict(core="none", n_back=None),
        weights=RL,
        inputs=("obs", "history"),
    ),
}

# The main comparison, in plotting order (a list, so the order is fixed)
CORE_VARIANTS = [
    "pfc_rl",                     # Wang style
    "pfc_readout_rl",             # control for Wang: effect of backpropagating RL losses to the RNN
    "pfc_nextobs_bg_obs_rl",      # Blanco-Pozo style
    "pfc_nextobs_bg_rl",          # control for Blanco-Pozo: effect of giving the BG layer the current observation
    "pfc_nextobs_bg_obs_e2e_rl",  # control for Blanco-Pozo: effect of backpropagating RL losses to the RNN
    "pfc_bg_obs_rl",              # control for Blanco-Pozo: effect of removing the prediction loss
    "pfc_bg_obs_e2e_rl",          # double control: RL to the RNN and no prediction loss
    "pfc_nextobs_rl"              # both SSL and RL in Wang style model
]

# Catch typos: every core variant must be defined above
_missing = [v for v in CORE_VARIANTS if v not in VARIANTS]
assert not _missing, f"CORE_VARIANTS names undefined variants: {_missing}"


def make_agent(variant, env, model=None, weights=None, **kwargs):
    """Build an RNNAgent for a named variant.

    `model` and `weights` dicts update the variant's own settings, e.g.
    make_agent("pfc_rl", env, model={"hidden_size": 32}, seed=0)
    Other keyword arguments (inputs, history_trials, gamma, lr, lr_bg, seed) go straight to RNNAgent.
    A variant's own learning rates (its "lr" entry) take precedence over lr and lr_bg passed
    here, so a training script's default learning rate doesn't overwrite them; pass
    own_lr=False to use the rates given here instead.
    """
    spec = VARIANTS[variant]
    if "inputs" in spec:
        kwargs = {"inputs": spec["inputs"], **kwargs}
    if kwargs.pop("own_lr", True) and "lr" in spec:
        kwargs = {**kwargs, **spec["lr"]}
    return RNNAgent(env,
                    model={**spec["model"], **(model or {})},
                    weights={**spec["weights"], **(weights or {})},
                    **kwargs)


# ---------------------------------------------------------------------- settings in full

# Every ModelConfig setting with a default (all but the sizes, which come from the task)
MODEL_DEFAULTS = {f.name: f.default for f in fields(ModelConfig) if f.default is not MISSING}

# Every RNNAgent setting with a default (all but env, model, weights and seed). Runs from before
# a setting existed behaved as its default does (e.g. clip_grad 1.0, obs_loss cross-entropy).
AGENT_DEFAULTS = {name: p.default for name, p in inspect.signature(RNNAgent).parameters.items()
                  if p.default is not inspect.Parameter.empty and name != "seed"}

# What runs trained before n_back and predict_via existed (before 27/11/26) did: the RNN ran
# through the whole episode, and the action reached the prediction heads at the readout
LEGACY_MODEL = {"n_back": None, "predict_via": "readout"}


def renamed(model=None, agent=None):
    """Old setting names in model/agent dicts translated to the current ones (in place):
    model "window" -> "n_back", agent "n_back" (trials in the "history" input) -> "history_trials"."""
    if model and "window" in model:
        model["n_back"] = model.pop("window")
    if agent and "n_back" in agent:
        agent["history_trials"] = agent.pop("n_back")


def full_settings(settings, saved=False):
    """A variant's resolved settings ({"model", "agent", "loss_weights"}) with every model and
    agent default filled in and old names translated, so that two sets of settings can be compared.
    saved=True: settings read from a results folder, which, if they predate predict_via, are
    completed with what those runs actually did (LEGACY_MODEL), not with today's defaults."""
    settings = copy.deepcopy(settings)
    model, agent = settings["model"], settings["agent"]
    renamed(model, agent)
    if saved and "predict_via" not in model:
        model.update({**LEGACY_MODEL, **{k: v for k, v in model.items() if k in LEGACY_MODEL}})
    settings["model"] = {**MODEL_DEFAULTS, **model}
    settings["model"]["predict"] = list(settings["model"]["predict"])
    settings["agent"] = agent = {**AGENT_DEFAULTS, **agent}
    agent["inputs"] = list(agent["inputs"])
    return settings


# ---------------------------------------------------------------------- names for figures
#
# Readable labels, relative to two reference models:
#   PFC     Wang et al.-style meta-RL with self-supervised prediction: an RNN trained end to end
#           by RL (linear policy/value readout) and to predict the next observation
#   PFC-BG  Blanco-Pozo et al.-style: the RNN trained only to predict the next observation, and a
#           ReLU "BG" layer, given the RNN state and the observation, trained by RL alone
# Modifiers say what differs: "no obs pred" (no prediction loss), "e2e RL" (RL gradients reach
# the RNN, for PFC-BG), "readout RL" (they reach only the linear readout, for PFC), "no BG obs"
# (the BG layer isn't given the observation).

VARIANT_LABELS = {
    "pfc_nextobs_rl": "PFC",
    "pfc_rl": "PFC (no obs pred)",
    "pfc_nextobs_readout_rl": "PFC (readout RL)",
    "pfc_readout_rl": "PFC (readout RL, no obs pred)",
    "pfc_nextobs_bg_obs_rl": "PFC-BG",
    "pfc_nextobs_bg_rl": "PFC-BG (no BG obs)",
    "pfc_nextobs_bg_obs_e2e_rl": "PFC-BG (e2e RL)",
    "pfc_nextobs_bg_e2e_rl": "PFC-BG (e2e RL, no BG obs)",
    "pfc_bg_obs_e2e_rl": "PFC-BG (e2e RL, no obs pred)",
    "pfc_bg_e2e_rl": "PFC-BG (e2e RL, no obs pred, no BG obs)",
    "pfc_bg_obs_rl": "PFC-BG (no obs pred)",
    "pfc_bg_rl": "PFC-BG (no obs pred, no BG obs)",
    # Older variants, kept so earlier jobs still run: the PFC-BG model with its sizes and
    # learning rates written in (16 x 10 units; jobs now set these in their configs), and with
    # or without the 30-step window (now the default)
    "pfc_nextobs_bg_obs_rl_bp_win30": "PFC-BG",
    "pfc_nextobs_bg_obs_rl_bp": "PFC-BG (no window)",
    "ff_history": "Feedforward",
}

BASELINE_LABELS = {
    "inference": "Inference", "model_based": "Model-based", "model_free": "Model-free",
    "bayes (ideal)": "Bayes (ideal)", "thompson": "Thompson sampling", "q_learning": "Q-learning",
}


def display_name(agent):
    """The label for an agent (variant or baseline) in figures; unknown names are kept as they
    are. Feedforward controls are named by their history length, e.g. ff_history_n4."""
    if agent in VARIANT_LABELS:
        return VARIANT_LABELS[agent]
    if agent in BASELINE_LABELS:
        return BASELINE_LABELS[agent]
    if agent.startswith("ff_history_n"):
        n = agent.rsplit("_n", 1)[1]
        return f"Feedforward (last {n} trial{'s' if n != '1' else ''})"
    return agent
