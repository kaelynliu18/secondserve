"""Minimal PPO (Schulman et al. 2017) for the tracking environment, CleanRL-style.

Gaussian policy with a linear mean kept near [-1, 1] by a soft bound penalty and a fixed
exploration std that decays on a schedule (both as in DeepMimic); KL early stopping,
separate value network, GAE, clipped surrogate, running observation normalisation.

History (decision 014): a learned std drifted upward in the first long run (0.37 to 0.68
by 25M steps), since with actions clipped in the environment extra noise cost nothing. A
tanh-bounded mean was tried next and failed worse: once an output saturated its gradient
vanished, and PPO drove all 48 outputs to +-1 within 1M steps.

Environments step in worker processes (`VecEnv`), or in-process when n_workers = 0.
"""

from __future__ import annotations

import multiprocessing as mp
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class PPOConfig:
    n_envs: int = 8
    n_workers: int = 0  # 0: step envs in this process
    rollout_steps: int = 64
    total_steps: int = 50_000
    epochs: int = 5
    minibatches: int = 4
    lr: float = 1e-4
    target_kl: float = 0.02  # stop an update's epochs early past this approximate KL
    bound_coef: float = 10.0  # penalty on policy means beyond +-1
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_coef: float = 0.5
    max_grad_norm: float = 1.0
    init_log_std: float = -2.3  # exploration std 0.10 at the start (actions are offsets of
    final_log_std: float = -3.2  # 0.15 rad per unit), decaying to 0.04 by the end
    hidden: tuple[int, ...] = (512, 256)
    helper_anneal_frac: float = 0.5  # fastest the helper may go 1 -> 0 (fraction of steps)
    helper_max_fall_rate: float = 0.5  # lower the helper only while fewer episodes fall
    helper_start: float = 1.0  # helper level at the start of training (0: never any help)
    seed: int = 0


class RunningNorm:
    """Running mean and variance of observations (parallel algorithm, Chan et al.)."""

    def __init__(self, dim: int) -> None:
        self.mean, self.var, self.count = np.zeros(dim), np.ones(dim), 1e-4

    def update(self, x: np.ndarray) -> None:
        bm, bv, n = x.mean(0), x.var(0), len(x)
        delta, tot = bm - self.mean, self.count + n
        self.mean = self.mean + delta * n / tot
        self.var = (self.var * self.count + bv * n + delta**2 * self.count * n / tot) / tot
        self.count = tot

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)


def _mlp(i: int, hidden: tuple[int, ...], o: int, out_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    for h in hidden:
        lin = nn.Linear(i, h)
        nn.init.orthogonal_(lin.weight, np.sqrt(2))
        nn.init.zeros_(lin.bias)
        layers += [lin, nn.ELU()]
        i = h
    out = nn.Linear(i, o)
    nn.init.orthogonal_(out.weight, out_gain)
    nn.init.zeros_(out.bias)
    return nn.Sequential(*layers, out)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, cfg: PPOConfig) -> None:
        super().__init__()
        self.pi = _mlp(obs_dim, cfg.hidden, act_dim, 0.01)
        self.v = _mlp(obs_dim, cfg.hidden, 1, 1.0)
        # Fixed, scheduled exploration noise (a buffer, not a parameter).
        self.register_buffer("log_std", torch.full((act_dim,), cfg.init_log_std))

    def mean(self, obs: torch.Tensor) -> torch.Tensor:
        return self.pi(obs)

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.mean(obs), self.log_std.exp())

    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        with torch.no_grad():
            o = torch.as_tensor(obs)
            a = self.mean(o) if deterministic else self.dist(o).sample()
        return a.numpy()


# -- vectorised environments --------------------------------------------------------------
def _worker(remote, make_env: Callable, seeds: list[int]) -> None:
    envs = [make_env(s) for s in seeds]
    while True:
        cmd, data = remote.recv()
        if cmd == "reset":
            remote.send([e.reset() for e in envs])
        elif cmd == "step":
            out = []
            for e, a in zip(envs, data, strict=True):
                o, r, d, info = e.step(a)
                if d:
                    info["final_obs"] = o
                    o = e.reset()
                out.append((o, r, d, info))
            remote.send(out)
        elif cmd == "helper":
            for e in envs:
                e.helper_scale = data
            remote.send(None)
        elif cmd == "close":
            remote.close()
            return


class VecEnv:
    """n_envs environments, split over n_workers processes (0: all in this process)."""

    def __init__(self, make_env: Callable, n_envs: int, n_workers: int, seed: int) -> None:
        self.n = n_envs
        seeds = [seed + i for i in range(n_envs)]
        if n_workers == 0:
            self.envs, self.remotes = [make_env(s) for s in seeds], None
        else:
            ctx = mp.get_context("spawn")
            chunks = np.array_split(np.array(seeds), n_workers)
            self.remotes, self.procs = [], []
            for chunk in chunks:
                parent, child = ctx.Pipe()
                p = ctx.Process(target=_worker, args=(child, make_env, chunk.tolist()), daemon=True)
                p.start()
                self.remotes.append(parent)
                self.procs.append(p)

    def reset(self) -> np.ndarray:
        if self.remotes is None:
            return np.array([e.reset() for e in self.envs])
        for r in self.remotes:
            r.send(("reset", None))
        return np.array([o for r in self.remotes for o in r.recv()])

    def step(self, actions: np.ndarray) -> list[tuple]:
        if self.remotes is None:
            out = []
            for e, a in zip(self.envs, actions, strict=True):
                o, rew, d, info = e.step(a)
                if d:
                    info["final_obs"] = o
                    o = e.reset()
                out.append((o, rew, d, info))
            return out
        parts = np.array_split(actions, len(self.remotes))
        for r, a in zip(self.remotes, parts, strict=True):
            r.send(("step", a))
        return [x for r in self.remotes for x in r.recv()]

    def set_helper(self, scale: float) -> None:
        if self.remotes is None:
            for e in self.envs:
                e.helper_scale = scale
            return
        for r in self.remotes:
            r.send(("helper", scale))
        for r in self.remotes:
            r.recv()

    def close(self) -> None:
        for r in self.remotes or []:
            r.send(("close", None))


# -- training -------------------------------------------------------------------------------
def train(
    make_env: Callable, cfg: PPOConfig, log: Callable[[dict], None] = print,
    evaluate: Callable[[ActorCritic, RunningNorm, int], dict] | None = None,
    eval_every: int = 10,
    checkpoint: Callable[[ActorCritic, RunningNorm, int], None] | None = None,
    checkpoint_every: int = 50,
) -> tuple[ActorCritic, RunningNorm]:  # fmt: skip
    """Train a tracking policy; `make_env(seed)` builds one environment."""
    torch.manual_seed(cfg.seed)
    probe = make_env(cfg.seed)
    obs_dim, act_dim = probe.obs_dim, probe.n_act
    venv = VecEnv(make_env, cfg.n_envs, cfg.n_workers, cfg.seed)
    net = ActorCritic(obs_dim, act_dim, cfg)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)
    norm = RunningNorm(obs_dim)
    obs_raw = venv.reset()
    norm.update(obs_raw)
    T, N = cfg.rollout_steps, cfg.n_envs
    n_updates = max(1, cfg.total_steps // (T * N))
    ep_ret, ep_len = np.zeros(N), np.zeros(N)
    helper, fall_rate = cfg.helper_start, 1.0
    helper_step = 1.0 / max(1.0, cfg.helper_anneal_frac * n_updates)
    for update in range(n_updates):
        frac = update / max(1, n_updates - 1)
        net.log_std.fill_(cfg.init_log_std + frac * (cfg.final_log_std - cfg.init_log_std))
        # Performance-gated curriculum: the helper only goes down while most episodes reach
        # the clip end, and never faster than the linear schedule.
        if update > 0 and fall_rate <= cfg.helper_max_fall_rate:
            helper = max(0.0, helper - helper_step)
        venv.set_helper(helper)
        n_fell = 0
        buf_o = np.zeros((T, N, obs_dim), np.float32)
        buf_a = np.zeros((T, N, act_dim), np.float32)
        buf_lp, buf_r, buf_d, buf_v = (np.zeros((T, N), np.float32) for _ in range(4))
        boot = np.zeros((T, N), np.float32)  # value of the final obs at time-limit truncation
        finished_ret, finished_len = [], []
        mean_abs = np.zeros((T, N), np.float32)
        helper_bw = []  # actual helper force per control step, body weights
        for t in range(T):
            o = norm(obs_raw)
            with torch.no_grad():
                ot = torch.as_tensor(o)
                dist = net.dist(ot)
                a = dist.sample()
                mean_abs[t] = dist.mean.abs().mean(-1).numpy()
                buf_lp[t] = dist.log_prob(a).sum(-1).numpy()
                buf_v[t] = net.v(ot).squeeze(-1).numpy()
            buf_o[t], buf_a[t] = o, a.numpy()
            out = venv.step(a.numpy())
            nxt = np.array([x[0] for x in out])
            buf_r[t] = [x[1] for x in out]
            buf_d[t] = [x[2] for x in out]
            for i, (_, r, d, info) in enumerate(out):
                if "helper_bw" in info and np.isfinite(info["helper_bw"]):
                    helper_bw.append(info["helper_bw"])
                ep_ret[i] += r
                ep_len[i] += 1
                if d:
                    if info.get("truncated"):
                        with torch.no_grad():
                            fo = torch.as_tensor(norm(info["final_obs"][None]))
                            boot[t, i] = cfg.gamma * float(net.v(fo))
                    n_fell += int(not info.get("truncated", False))
                    finished_ret.append(ep_ret[i])
                    finished_len.append(ep_len[i])
                    ep_ret[i], ep_len[i] = 0, 0
            obs_raw = nxt
            norm.update(nxt)
        if finished_len:
            fall_rate = n_fell / len(finished_len)
        with torch.no_grad():
            last_v = net.v(torch.as_tensor(norm(obs_raw))).squeeze(-1).numpy()
        adv = np.zeros((T, N), np.float32)
        gae = np.zeros(N, np.float32)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else buf_v[t + 1]
            nonterm = 1.0 - buf_d[t]
            delta = buf_r[t] + boot[t] + cfg.gamma * nv * nonterm - buf_v[t]
            gae = delta + cfg.gamma * cfg.gae_lambda * nonterm * gae
            adv[t] = gae
        ret = adv + buf_v
        b_o = torch.as_tensor(buf_o.reshape(T * N, -1))
        b_a = torch.as_tensor(buf_a.reshape(T * N, -1))
        b_lp, b_adv, b_ret = (torch.as_tensor(x.reshape(-1)) for x in (buf_lp, adv, ret))
        idx = np.arange(T * N)
        mb = T * N // cfg.minibatches
        kl, epochs_run = 0.0, 0
        for _ in range(cfg.epochs):
            np.random.shuffle(idx)
            kls = []
            for s in range(0, T * N, mb):
                j = idx[s : s + mb]
                dist = net.dist(b_o[j])
                lp = dist.log_prob(b_a[j]).sum(-1)
                log_ratio = lp - b_lp[j]
                ratio = log_ratio.exp()
                a_n = (b_adv[j] - b_adv[j].mean()) / (b_adv[j].std() + 1e-8)
                pg = -torch.min(ratio * a_n, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a_n).mean()
                vl = ((net.v(b_o[j]).squeeze(-1) - b_ret[j]) ** 2).mean()
                bound = (torch.relu(dist.mean.abs() - 1.0) ** 2).sum(-1).mean()
                loss = pg + cfg.value_coef * vl + cfg.bound_coef * bound
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    kls.append(float(((ratio - 1) - log_ratio).mean()))
            kl, epochs_run = float(np.mean(kls)), epochs_run + 1
            if kl > cfg.target_kl:
                break
        stats = {
            "update": update + 1, "steps": (update + 1) * T * N, "helper": round(helper, 3),
            "ep_return": float(np.mean(finished_ret)) if finished_ret else float("nan"),
            "ep_len": float(np.mean(finished_len)) if finished_len else float("nan"),
            "reward": float(buf_r.mean()), "log_std": float(net.log_std.mean()),
            "fall_rate": float(fall_rate), "kl": kl, "epochs_run": epochs_run,
            "action_mean_abs": float(mean_abs.mean()),
            "helper_bw_mean": float(np.mean(helper_bw)) if helper_bw else float("nan"),
            "helper_bw_p95": float(np.percentile(helper_bw, 95)) if helper_bw else float("nan"),
        }  # fmt: skip
        if evaluate and ((update + 1) % eval_every == 0 or update == n_updates - 1):
            stats.update(evaluate(net, norm, update + 1))
        log(stats)
        if checkpoint and (update + 1) % checkpoint_every == 0:
            checkpoint(net, norm, update + 1)
    venv.close()
    return net, norm
