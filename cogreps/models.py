"""
Neural network models.
Author: patrick.mccarthy@dpag.ox.ac.uk

One configurable recurrent model covers every network variant. A variant is a ModelConfig,
not a class: which heads exist, what the readout sees, and where gradients may flow.
"""

from dataclasses import dataclass

import torch
from torch import nn

class NoCore(nn.Module):
    """No recurrence: passes the input straight through, so the model is feedforward."""

    def forward(self, x, h=None):
        return x, None


# Core types, selected by name in the config ("none" = feedforward control)
CORES = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM, "none": NoCore}

# Prediction targets the model can have heads for. Each head predicts, from the RNN's state
# and the action just taken, a_t (how the action gets in: see `predict_via` below):
#   "obs":    the next observation o_{t+1}
#   "reward": the reward r_t earned by a_t
#   "action": the next action a_{t+1}
PREDICTION_TARGETS = ("obs", "reward", "action")

# How the action just taken reaches the prediction heads:
#   "core":    one extra step of the RNN from h_t, whose input is the action just taken with the
#              observation (and reward) blanked; the heads read the state after it. That step is
#              only used for predicting and isn't carried on. The RNN itself combines the action
#              with the history. (Blanco-Pozo et al. 2024's code: the PFC predicts the current
#              observation from the history with that observation masked.)
#   "readout": the heads read h_t with the action concatenated (the action only enters linearly).
PREDICT_VIA = ("core", "readout")


@dataclass
class ModelConfig:
    input_dim: int                     # length of the input vector (built by the agent)
    obs_dim: int                       # number of observation types
    n_actions: int
    core: str = "gru"                  # "rnn", "gru", "lstm" or "none" (feedforward)
    hidden_size: int = 64
    readout_hidden: int | None = 64    # None: linear policy/value off the RNN; int: one ReLU layer
    readout_obs: bool = False          # also feed the current observation to the readout
    detach_readout: bool = False       # True: RL losses train the readout only, never the RNN
    freeze_core: bool = False          # True: RNN weights are never trained (untrained-core control)
    predict: tuple = ()                # prediction heads, any of PREDICTION_TARGETS
    predict_via: str = "core"          # how the action taken reaches the heads: see PREDICT_VIA
    n_back: int | None = 30            # int: at each step the RNN is run afresh, from a zero state,
                                       # over only the last n_back inputs (zeros before the session
                                       # starts), so it remembers, and passes gradients back through,
                                       # nothing older (as in Blanco-Pozo et al. 2024's code, 30).
                                       # None: it runs through the whole episode, carrying its state.
                                       # Recurrent cores only (feedforward variants set None).


class RecurrentModel(nn.Module):
    """RNN core, with a policy/value readout and optional prediction heads.

        inputs ──► RNN core ──► hidden ──┬──► readout ──► policy logits, value
                                         └──► prediction heads (given the action taken)
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        H = cfg.hidden_size

        # Recurrent core (or none: then the "hidden state" is just the input)
        if cfg.predict_via not in PREDICT_VIA:
            raise ValueError(f"predict_via must be one of {PREDICT_VIA}, not {cfg.predict_via!r}")
        via_core = bool(cfg.predict) and cfg.predict_via == "core"
        if cfg.core == "none":
            if cfg.n_back:
                raise ValueError("n_back needs a recurrent core (set n_back=None)")
            if via_core:
                raise ValueError('predict_via="core" needs a recurrent core (use "readout")')
            self.core = NoCore()
            H = cfg.input_dim
        else:
            if via_core and cfg.core == "lstm" and not cfg.n_back:
                # the extra step starts from each step's state, and nn.LSTM only returns h, not c
                raise ValueError('predict_via="core" with n_back=None needs an "rnn" or "gru" core')
            self.core = CORES[cfg.core](cfg.input_dim, H, batch_first=True)
        if cfg.freeze_core:
            self.core.requires_grad_(False)

        # Readout: identity (linear policy/value straight off the RNN) or one hidden ReLU layer
        readout_in = H + (cfg.obs_dim if cfg.readout_obs else 0)
        if cfg.readout_hidden is None:
            self.readout = nn.Identity()
            readout_out = readout_in
        else:
            self.readout = nn.Sequential(nn.Linear(readout_in, cfg.readout_hidden), nn.ReLU())
            readout_out = cfg.readout_hidden

        # Policy (action logits) and value (expected future reward) from the readout
        self.policy = nn.Linear(readout_out, cfg.n_actions)
        self.value = nn.Linear(readout_out, 1)

        # Prediction heads, one per target: linear, reading the state after the extra RNN step
        # (predict_via "core") or the RNN state with the action taken ("readout")
        out_dims = {"obs": cfg.obs_dim, "reward": 1, "action": cfg.n_actions}
        for target in cfg.predict:
            if target not in PREDICTION_TARGETS:
                raise ValueError(f"Unknown prediction target {target!r}")
        head_in = H if via_core else H + cfg.n_actions
        self.pred = nn.ModuleDict({t: nn.Linear(head_in, out_dims[t]) for t in cfg.predict})

    def forward(self, x, obs_onehot=None, h=None):
        """Run the model over a sequence.

        Args:
            x: inputs, [batch, time, input_dim]
            obs_onehot: current observations, [batch, time, obs_dim] (only needed if readout_obs)
            h: initial recurrent state (None = zeros)

        Returns:
            dict with "hidden" [B, T, H], "logits" [B, T, n_actions], "value" [B, T],
            and "h", the final recurrent state for continuing the sequence (with n_back: the
            last n_back - 1 inputs, which is all the next step needs). With n_back, also
            "context": the inputs the windows were cut from (for predictions()).
        """
        extra = {}
        if self.cfg.n_back:
            hidden, h, extra["context"] = self.windowed_core(x, h)
        else:
            hidden, h = self.core(x, h)

        # Stop RL gradients reaching the RNN if requested
        readout_in = hidden.detach() if self.cfg.detach_readout else hidden
        if self.cfg.readout_obs:
            readout_in = torch.cat([readout_in, obs_onehot], dim=-1)
        features = self.readout(readout_in)

        return {
            "hidden": hidden,
            "logits": self.policy(features),
            "value": self.value(features).squeeze(-1),
            "h": h,
            **extra,
        }

    def select_state(self, keep, old, new):
        """Recurrent state per batch row: `old` where keep is True, `new` elsewhere.

        Used to freeze the state of episodes that have already ended while others in the
        batch carry on. Handles every core's state: GRU/RNN [layers, B, H], LSTM (h, c),
        the windowed core's recent inputs [B, n_back - 1, D], and None (no recurrence).
        """
        if new is None:
            return None
        if isinstance(new, tuple):
            old = old if old is not None else (None,) * len(new)
            return tuple(self.select_state(keep, o, n) for o, n in zip(old, new))
        if old is None:
            old = torch.zeros_like(new)  # the initial (zero) state
        shape = [1] * new.dim()
        shape[0 if self.cfg.n_back else 1] = -1  # where the batch dimension is
        return torch.where(keep.view(shape), old, new)

    def windowed_core(self, x, recent=None):
        """Run the RNN over the last n_back inputs at every step, each time from a zero state.

        recent: the n_back - 1 inputs before x ([B, n_back - 1, D]; None = zeros, i.e. the start
        of a session). Returns the RNN output at each step ([B, T, H]), the new `recent`, and
        the inputs the windows were cut from ([B, n_back - 1 + T, D]).
        """
        B, T, D = x.shape
        k = self.cfg.n_back
        if recent is None:
            recent = x.new_zeros(B, k - 1, D)
        inputs = torch.cat([recent, x], dim=1)                          # [B, k - 1 + T, D]
        windows = inputs.unfold(1, k, 1).transpose(2, 3).reshape(B * T, k, D)  # step t: inputs t-k+1..t
        out, _ = self.core(windows)                                     # each window from zero
        hidden = out[:, -1].reshape(B, T, -1)                           # output at each window's end
        return hidden, (inputs[:, -(k - 1):] if k > 1 else inputs[:, :0]), inputs

    def predictions(self, out, action_onehot, masked=None):
        """Prediction-head outputs (logits) for each target, given the actions taken.

        out: forward()'s output for the sequence. action_onehot: the actions taken [B, T, A].
        masked: (predict_via "core") the extra step's input at each step [B, T, D]: the action
        just taken, with the observation and reward blank (built by the agent, which knows the
        input layout).
        """
        hidden = out["hidden"]
        if self.cfg.predict_via == "readout":
            z = torch.cat([hidden, action_onehot], dim=-1)
            return {target: head(z) for target, head in self.pred.items()}
        if masked is None:
            raise ValueError('predict_via="core" needs the masked inputs')
        B, T, D = masked.shape
        k = self.cfg.n_back
        if k:
            # The window the paper's masked history is: the last n_back - 1 real inputs, then
            # the masked step, run from a zero state
            context = out["context"]                                     # [B, k - 1 + T, D]
            if k > 1:
                past = context.unfold(1, k - 1, 1)[:, 1:].transpose(2, 3)  # step t: inputs t-k+2..t
                windows = torch.cat([past, masked[:, :, None]], dim=2)   # [B, T, k, D]
            else:
                windows = masked[:, :, None]
            z, _ = self.core(windows.reshape(B * T, k, D))
        else:
            # One step from each step's state (a 1-layer GRU/RNN's output is its state)
            h0 = hidden.reshape(1, B * T, -1).contiguous()
            z, _ = self.core(masked.reshape(B * T, 1, D), h0)
        z = z[:, -1].reshape(B, T, -1)
        return {target: head(z) for target, head in self.pred.items()}
