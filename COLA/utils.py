from collections import deque
import numpy as np
import torch


def reset_env(env, **kwargs):
    state = env.reset(**kwargs)
    if isinstance(state, tuple):
        state = state[0]
    return state


def promote_unwrapped_attrs(env, *attrs):
    base_env = env.unwrapped if hasattr(env, "unwrapped") else env
    for attr in attrs:
        if hasattr(base_env, attr):
            setattr(env, attr, getattr(base_env, attr))
    return env


def seed_env(env, seed):
    if hasattr(env, "reset"):
        reset_env(env, seed=seed)
    elif hasattr(env, "seed"):
        env.seed(seed)

    if hasattr(env, "action_space") and hasattr(env.action_space, "seed"):
        env.action_space.seed(seed)


def step_env(env, action):
    transition = env.step(action)
    if len(transition) == 5:
        next_state, reward, terminated, truncated, info = transition
        done = terminated or truncated
        return next_state, reward, done, info
    return transition


def to_batch(state, action, reward, next_state, done, device):
    state = torch.FloatTensor(state).unsqueeze(0).to(device)
    preference = torch.FloatTensor(state).unsqueeze(0).to(device)
    action = torch.FloatTensor([action]).view(1, -1).to(device)
    reward = torch.FloatTensor([reward]).unsqueeze(0).to(device)
    next_state = torch.FloatTensor(next_state).unsqueeze(0).to(device)
    done = torch.FloatTensor([done]).unsqueeze(0).to(device)
    return state, preference, action, reward, next_state, done


def update_params(optim, network, loss, grad_clip=None, retain_graph=False):
    optim.zero_grad()
    with torch.autograd.set_detect_anomaly(True):
        loss.backward(retain_graph=retain_graph)
    if grad_clip is not None:
        for p in network.modules():
            torch.nn.utils.clip_grad_norm_(p.parameters(), grad_clip)
    optim.step()


def soft_update(target, source, tau):
    for t, s in zip(target.parameters(), source.parameters()):
        t.data.copy_(t.data * (1.0 - tau) + s.data * tau)


def hard_update(target, source):
    target.load_state_dict(source.state_dict())


def grad_false(network):
    for param in network.parameters():
        param.requires_grad = False


class RunningMeanStats:

    def __init__(self, n=10):
        self.n = n
        self.stats = deque(maxlen=n)

    def append(self, x):
        self.stats.append(x)

    def get(self):
        return np.mean(self.stats)
