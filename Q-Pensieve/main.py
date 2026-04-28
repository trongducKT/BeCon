import os
import argparse
from datetime import datetime
import gymnasium as gym
import torch
import numpy as np
import random
from pathlib import Path
import sys

from agent import SacAgent
from env_setup import ensure_envs_registered

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--env_id', type=str, default='dst_d-v0')
    parser.add_argument('--cuda', dest='cuda', action='store_true', default=False)
    parser.add_argument('--cpu', dest='cuda', action='store_false')
    parser.add_argument('--cuda_device', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--prefer', type=int, default=4)
    parser.add_argument('--buf_num', type=int, default=0)
    parser.add_argument('--q_freq', type=int, default=1000)
    parser.add_argument('--total_steps', type=int, default=1500000)
    parser.add_argument('--eval_interval', type=int, default=50000)
    parser.add_argument('--save_interval', type=int, default=100000)
    parser.add_argument('--eval_episodes', type=int, default=3)
    parser.add_argument('--log_dir', type=str, default=None)
    parser.add_argument('--results_dir', type=str, default=None)
    parser.add_argument('--comparison_budget', type=float, default=0.0)
    parser.add_argument('--comparison_action_cost_coef', type=float, default=0.0)
    args = parser.parse_args()

    # You can define configs in the external json or yaml file.
    configs = {
        'num_steps': args.total_steps,
        'batch_size': 256,#256
        'lr': 0.0003,
        'hidden_units': [256, 256],
        'memory_size': 1e6,
        'prefer_num': args.prefer,
        'buf_num': args.buf_num,
        'gamma': 0.99,
        'tau': 0.005,
        'entropy_tuning': True,
        'ent_coef': 0.2,  # It's ignored when entropy_tuning=True.
        'multi_step': 1,
        'per': False,  # prioritized experience replay
        'alpha': 0.6,  # It's ignored when per=False.
        'beta': 0.4,  # It's ignored when per=False.
        'beta_annealing': 0.0001,  # It's ignored when per=False.
        'grad_clip': None,
        'updates_per_step': 1,
        'start_steps': 10000,
        'log_interval': 10,
        'target_update_interval': 1,
        'eval_interval': args.eval_interval,
        'cuda': args.cuda,
        'seed': args.seed,
        'cuda_device': args.cuda_device,
        'q_frequency': args.q_freq,
        'model_saved_step': args.save_interval,
        'save_interval': args.save_interval,
        'eval_episodes': args.eval_episodes,
        'comparison_budget': args.comparison_budget,
        'comparison_action_cost_coef': args.comparison_action_cost_coef,
    }
    ensure_envs_registered()
    env = gym.make(args.env_id, disable_env_checker=True)
    
    default_log_dir = os.path.join(
        'logs', args.env_id,
        f'MOSAC-set{args.prefer}-buf{args.buf_num}-seed{args.seed}_freq{args.q_freq}')
    log_dir = args.log_dir or default_log_dir
    results_dir = args.results_dir or os.path.join(log_dir, 'results')

    agent = SacAgent(env=env, log_dir=log_dir, results_dir=results_dir, **configs)
    agent.run()


if __name__ == '__main__':
    run()
