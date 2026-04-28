import os
import sys
import torch
import wandb
from pathlib import Path
cpu_num = 1
os.environ ['OMP_NUM_THREADS'] = str(cpu_num)
os.environ ['OPENBLAS_NUM_THREADS'] = str(cpu_num)
os.environ ['MKL_NUM_THREADS'] = str(cpu_num)
os.environ ['VECLIB_MAXIMUM_THREADS'] = str(cpu_num)
os.environ ['NUMEXPR_NUM_THREADS'] = str(cpu_num)
torch.set_num_threads(cpu_num)
import argparse
from datetime import datetime
try:
    import gymnasium as gym
except ModuleNotFoundError:  # pragma: no cover - compatibility with older stacks
    import gym
sys.modules.setdefault("gym", gym)
import numpy as np
import random

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from environments import *
from wandb_utils import init_wandb_run
from utils import promote_unwrapped_attrs

from agent import SacAgent
def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--env_id', type=str, default='dst_d-v0')
    parser.add_argument('--total-steps', '--num_steps', dest='num_steps', type=int, default=8000000)
    parser.add_argument('--cuda', dest='cuda', action='store_true')
    parser.add_argument('--cpu', dest='cuda', action='store_false')

    parser.add_argument('--Use_Policy_Preference', action='store_true', default=False)
    parser.add_argument('--Use_Critic_Preference', action='store_true', default=False)
    parser.add_argument('--Policy_use_latent', action='store_true', default=False)
    parser.add_argument('--Policy_use_s', action='store_true', default=False)
    parser.add_argument('--Policy_use_w', action='store_true', default=False)
    parser.add_argument('--Critic_use_s', action='store_true', default=False)
    parser.add_argument('--Critic_use_a', action='store_true', default=False)
    parser.add_argument('--Use_pc_grad', action='store_true', default=False)

    parser.add_argument('--Critic_use_both', action='store_true', default=False)

    parser.add_argument('--step_random', action='store_true', default=False)

    parser.add_argument('--use_encoder_hardupdate', action='store_true', default=False)

    parser.add_argument('--Policy_use_target', action='store_true', default=False)

    parser.add_argument('--train_with_fixed_preference', action='store_true', default=False)

    parser.add_argument('--encoder_update_freq', type=int, default=1)

    parser.add_argument('--pop_size', type=int, default=4)
    parser.add_argument('--cuda_device', type=int, default=-1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--prefer', type=int, default=0)
    parser.add_argument('--buf_num', type=int, default=0)
    parser.add_argument('--q_freq', type=int, default=1000)
    parser.add_argument('--ref_point', type=float, nargs='+', default=[0., 0.])
    parser.add_argument('--ent_coef', type=float,default=0.2)
    parser.add_argument('--gamma', type=float, default=0.99)

    parser.add_argument('--iso_sigma', type=float, default=0.01)
    parser.add_argument('--line_sigma', type=float, default=0.2)
    parser.add_argument('--EA_policy_num', type=int, default=1)
    parser.add_argument('--RL_policy_num', type=int, default=1)
    parser.add_argument('--warm_steps', type=int, default=8000000)

    parser.add_argument('--latent_dim', type=int, default=50)

    parser.add_argument('--regular_alpha', type=float, default=0.1)
    parser.add_argument('--reward_coef', type=float, default=0.2)
    parser.add_argument('--dynamic_coef', type=float, default=0.2)
    parser.add_argument('--value_coef', type=float, default=0.2)

    parser.add_argument('--use_avg', action='store_true', default=False)

    parser.add_argument('--old_Q_update_freq', type=int, default=1)

    parser.add_argument('--regular_bar', type=float, default=0.2)
    parser.add_argument('--eval_interval', type=int, default=50000)
    parser.add_argument('--save_interval', type=int, default=50000)
    parser.add_argument('--eval_episodes', type=int, default=3)
    parser.add_argument('--log_dir', type=str, default=None)
    parser.add_argument('--results_dir', type=str, default=None)
    parser.add_argument('--comparison_budget', type=float, default=0.0)
    parser.add_argument('--comparison_action_cost_coef', type=float, default=0.0)

    parser.add_argument('--consider_other', action='store_true', default=False)
    parser.set_defaults(cuda=None)

    args = parser.parse_args()

    if args.cuda is None:
        args.cuda = torch.cuda.is_available()
    elif args.cuda and not torch.cuda.is_available():
        print("CUDA was requested but is not available. Falling back to CPU.")
        args.cuda = False

    if args.cuda and args.cuda_device >= 0 and torch.cuda.is_available():
        torch.cuda.set_device(args.cuda_device)

    name = "COLA_Consider_other_"+str(args.consider_other)+"_Regular_bar_"+ str(args.regular_bar)+"_Freq_"+str(args.old_Q_update_freq)+"_Regular_" + str(args.regular_alpha) + "_Critic_infos_"  + str(args.Critic_use_both) + "_"+str(args.use_avg)+"_"+str(args.Critic_use_s) + "_"+ str(args.Critic_use_a)+"_"+str(args.Policy_use_latent)+str(args.Policy_use_s)+"_"+str(args.Policy_use_w)+ "_Env_" + str(args.env_id)

    # You can define configs in the external json or yaml file.
    configs = {
        'num_steps': args.num_steps,
        'batch_size': 256,#256
        'lr': 0.0003,
        'hidden_units': [256, 256],
        'memory_size': 1e6,
        'prefer_num': args.prefer,
        'buf_num': args.buf_num,
        'gamma': args.gamma,
        'tau': 0.005,
        'entropy_tuning': True,
        'ent_coef': args.ent_coef, #0.2,  # It's ignored when entropy_tuning=True.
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
        'save_interval': args.save_interval,
        'eval_episodes': args.eval_episodes,
        'cuda': args.cuda,
        'seed': args.seed,
        'cuda_device': args.cuda_device,
        'q_frequency': args.q_freq,
        'model_saved_step': 100000,
        'Use_Policy_Preference': args.Use_Policy_Preference,
        'Use_Critic_Preference': args.Use_Critic_Preference,
        'train_with_fixed_preference': args.train_with_fixed_preference,
        'iso_sigma':args.iso_sigma,
        'line_sigma':args.line_sigma,
        'EA_policy_num': args.EA_policy_num,
        'warm_steps':args.warm_steps,
        'RL_policy_num': args.RL_policy_num,
        'latent_dim': args.latent_dim,
        'reward_coef': args.reward_coef,
        'dynamic_coef': args.dynamic_coef,
        'value_coef': args.value_coef,
        'Policy_use_latent': args.Policy_use_latent,
        'Policy_use_s': args.Policy_use_s,
        'Policy_use_w': args.Policy_use_w,
        'Critic_use_s': args.Critic_use_s,
        'Critic_use_a': args.Critic_use_a,
        'Policy_use_target': args.Policy_use_target,
        'encoder_update_freq': args.encoder_update_freq,
        'use_avg': args.use_avg,
        'Critic_use_both': args.Critic_use_both,
        'use_encoder_hardupdate': args.use_encoder_hardupdate,
        'regular_alpha': args.regular_alpha,
        'Wandb_name': name + "_" + str(args.seed),
        'Use_pc_grad': args.Use_pc_grad,
        'step_random': args.step_random,
        'old_Q_update_freq': args.old_Q_update_freq,
        'regular_bar': args.regular_bar,
        'consider_other': args.consider_other,
        'comparison_budget': args.comparison_budget,
        'comparison_action_cost_coef': args.comparison_action_cost_coef,
    }

    env = gym.make(
        args.env_id,
        disable_env_checker=True,
    )
    promote_unwrapped_attrs(env, "reward_num", "max_episode_steps", "obj_dim")
    configs['ref_point'] = [0.0,0.0]

    default_log_dir = os.path.join(
        'logs', args.env_id,
        f'MOSAC_with_Ep_recorder-set{args.prefer}-buf{args.buf_num}-seed{args.seed}_freq{args.q_freq}')
    log_dir = args.log_dir or default_log_dir
    results_dir = args.results_dir or os.path.join(log_dir, 'results')
    our_wandb = init_wandb_run(project="COLA", name=name)
    agent = SacAgent(env_id=args.env_id, env=env, log_dir=log_dir, results_dir=results_dir, **configs)
    agent.run(our_wandb)


if __name__ == '__main__':
    run()
