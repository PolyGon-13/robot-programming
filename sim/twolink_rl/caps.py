import os

import torch


def _caps_loss(alg, lam_t, lam_s, sigma, n):
    storage = alg.storage
    obs = storage.observations
    dones = storage.dones.squeeze(-1).bool()
    steps, envs = dones.shape
    dev = dones.device
    t = torch.randint(0, steps - 1, (n,), device=dev)
    e = torch.randint(0, envs, (n,), device=dev)
    keep = ~dones[t, e]
    t, e = t[keep], e[keep]
    policy = alg.policy
    o_t = obs[t, e]
    mu_t = policy.act_inference(o_t)
    loss = torch.zeros((), device=dev)
    if lam_t > 0:
        mu_next = policy.act_inference(obs[t + 1, e])
        loss = loss + lam_t * (mu_t - mu_next).pow(2).sum(-1).mean()
    if lam_s > 0:
        raw = policy.get_actor_obs(o_t)
        norm = policy.actor_obs_normalizer
        std = norm._std + norm.eps if hasattr(norm, "_std") else torch.ones_like(raw[:1])
        noisy = raw + sigma * std * torch.randn_like(raw)
        mu_noisy = policy.actor(norm(noisy))
        loss = loss + lam_s * (mu_t - mu_noisy).pow(2).sum(-1).mean()
    return loss


def install():
    lam_t = float(os.environ.get("CAPS_T", "0"))
    lam_s = float(os.environ.get("CAPS_S", "0"))
    if lam_t <= 0 and lam_s <= 0:
        return
    sigma = float(os.environ.get("CAPS_SIGMA", "0.05"))
    n = int(os.environ.get("CAPS_N", "8192"))
    from rsl_rl.algorithms import ppo as ppo_mod

    orig_init = ppo_mod.PPO.__init__

    def init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        state = {"calls": 0}

        def hook(optimizer, args, kwargs):
            if self.storage is None or self.storage.observations is None:
                return
            with torch.enable_grad():
                loss = _caps_loss(self, lam_t, lam_s, sigma, n)
                loss.backward()
            state["calls"] += 1
            if state["calls"] % 500 == 1:
                print(f"[CAPS] lam_t {lam_t} lam_s {lam_s} sigma {sigma} loss {loss.item():.5f}", flush=True)

        self.optimizer.register_step_pre_hook(hook)
        print(f"[CAPS] installed: lam_t {lam_t}, lam_s {lam_s}, sigma {sigma}, samples {n}", flush=True)

    ppo_mod.PPO.__init__ = init
