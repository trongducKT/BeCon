import os
import visdom
import numpy as np
import torch
import copy
import json
import sys
from torch.optim import Adam
from torch.utils.tensorboard import SummaryWriter
from rltorch.memory import MultiStepMemory, PrioritizedMemory
from base import QMemory

from model import TwinnedQNetwork, GaussianPolicy
from utils import grad_false, hard_update, soft_update, to_batch,\
    update_params, RunningMeanStats
import random
from multi_step import *
from datetime import datetime
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))
TABLE_DIR = Path(__file__).resolve().parent

from comparison.common import (
    build_test_config,
    compute_action_cost,
    default_preferences,
    summarize_eval,
    write_eval_result,
    write_test_config,
)
from comparison.drift_eval import (
    drift_eval_config_from_env,
    drift_eval_test_config,
    evaluate_observed_preference_story,
)

#PREF = [[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4], [0.5, 0.5], [0.4, 0.6], [0.3, 0.7], [0.2, 0.8],[0.1,0.9]]

p_name= ['9505','9010','8515','8020','7525','7030','6535','6040','5545','5050','4555','4060','3565','3070','2575','2080','1585','1090','0595']
PREF = [[0.95,0.05],[0.9, 0.1], [0.85, 0.15], [0.8, 0.2], [0.75, 0.25], [0.7, 0.3], [0.65, 0.35], [0.6, 0.4], [0.55, 0.35], [0.5, 0.5], [0.45, 0.55], [0.4, 0.6], [0.35, 0.65], [0.3, 0.7], [0.25, 0.75],[0.2, 0.8], [0.15,0.85] ,[0.1,0.9]]


def load_pref_table(reward_num):
    if reward_num == 3:
        return np.load(TABLE_DIR / "3pref_table.npy")
    if reward_num == 4:
        return np.load(TABLE_DIR / "4pref_table.npy")
    if reward_num == 5:
        return np.load(TABLE_DIR / "5pref_table.npy")
    if reward_num == 2:
        return np.asarray(PREF, dtype=np.float32)
    return default_preferences(reward_num)


class QMonitor(object):
    def __init__(self,train=True):
        a=1
    def update(self, eps, a, b, c, d):
        a=1
        
class Monitor(object):

    def __init__(self, spec,path):

        env_name = spec['env_name']
        set_num = spec['set_num']
        buf_num = spec['buf_num']
        self.vis = visdom.Visdom(env = f'MOSAC{datetime.now().strftime("%m%d")}-{env_name}_pref{set_num}_buf{buf_num}' ,port = 8097)
        self.spec = spec
        if spec['pref'][0] == 0.9:
            print(999)
            self.path = os.path.join(path,'reward_log91.npz')
        elif spec['pref'][0] == 0.5:
            print(555)
            self.path = os.path.join(path,'reward_log55.npz')
        elif spec['pref'][0] == 0.1:
            print(111)
            self.path = os.path.join(path,'reward_log19.npz')


        self.value_window = None
        self.text_window = None

    def update(self, eps, tot_reward, Rew_1, Rew_2, loss):

        if self.value_window == None:
            self.tot_t = np.array([tot_reward])
            self.rew_1_t = np.array([Rew_1])
            self.rew_2_t = np.array([Rew_2])
            self.loss_t = np.array([loss])
            self.value_window = self.vis.line(X=torch.Tensor([eps]).cpu(),
                                              Y=torch.Tensor([tot_reward, Rew_1, Rew_2, loss]).unsqueeze(0).cpu(),
                                              opts=dict(xlabel='steps_per10000',
                                                        ylabel='Reward value',
                                                        title='Value Dynamics ' + str(self.spec['pref']) + ' ' + str(self.spec['seed']),
                                                        legend=['Total Reward', 'forward_reward', 'ctrl cost','loss']))
        else:
            #Smoothing
            self.tot_t = np.append(self.tot_t, tot_reward)
            tot_reward = np.mean(self.tot_t[-20:])
            
            self.rew_1_t = np.append(self.rew_1_t, Rew_1)
            Rew_1 = np.mean(self.rew_1_t[-20:])
            
            self.rew_2_t = np.append(self.rew_2_t, Rew_2)
            Rew_2 = np.mean(self.rew_2_t[-20:])
            
            if hasattr(self, 'path'):
                np.savez(self.path,tot=self.tot_t, rew_1 = self.rew_1_t, rew_2 = self.rew_2_t)
            
            self.loss_t = np.append(self.loss_t, loss)
            loss = np.mean(self.loss_t[-20:])

            self.vis.line(
                X=torch.Tensor([eps]).cpu(),
                Y=torch.Tensor([tot_reward, Rew_1, Rew_2, loss]).unsqueeze(0).cpu(),
                win=self.value_window,
                update='append')

class SacAgent:

    def __init__(self, env, log_dir, num_steps=3000000, batch_size=256, 
                 lr=0.0003, hidden_units=[256, 256], memory_size=1e6, prefer_num = 8, buf_num = 0,
                 gamma=0.99, tau=0.005, entropy_tuning=True, ent_coef=0.2,
                 multi_step=1, per=False, alpha=0.6, beta=0.4,
                 beta_annealing=0.0001, grad_clip=None, updates_per_step=1,
                 start_steps=10000, log_interval=10, target_update_interval=1,
                 eval_interval=1000, cuda=True, seed=0, cuda_device=0, q_frequency=1000, model_saved_step=100000,
                 save_interval=100000, eval_episodes=3, results_dir=None, comparison_budget=0.0, comparison_action_cost_coef=0.0):
        self.env = env
        self.seed = int(seed)
        self.checkpoint_config = {
            "env_id": getattr(getattr(env, "spec", None), "id", "unknown"),
            "num_steps": int(num_steps),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "hidden_units": list(hidden_units),
            "memory_size": int(memory_size),
            "prefer_num": int(prefer_num),
            "buf_num": int(buf_num),
            "gamma": float(gamma),
            "tau": float(tau),
            "entropy_tuning": bool(entropy_tuning),
            "ent_coef": float(ent_coef),
            "multi_step": int(multi_step),
            "per": bool(per),
            "alpha": float(alpha),
            "beta": float(beta),
            "beta_annealing": float(beta_annealing),
            "grad_clip": grad_clip,
            "updates_per_step": int(updates_per_step),
            "start_steps": int(start_steps),
            "log_interval": int(log_interval),
            "target_update_interval": int(target_update_interval),
            "eval_interval": int(eval_interval),
            "cuda": bool(cuda),
            "seed": int(seed),
            "cuda_device": int(cuda_device),
            "q_frequency": int(q_frequency),
            "model_saved_step": int(model_saved_step),
            "save_interval": int(save_interval),
            "eval_episodes": int(eval_episodes),
            "comparison_budget": float(comparison_budget),
            "comparison_action_cost_coef": float(comparison_action_cost_coef),
        }

        torch.manual_seed(seed)
        if cuda:
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cudnn.deterministic = True  # It harms a performance.
        torch.backends.cudnn.benchmark = False
        self._seed_env(seed)
        self.q_frequency = q_frequency
        self.QM = QMonitor()
        
        self.device = torch.device(
            "cuda" if cuda and torch.cuda.is_available() else "cpu")
        self.unwrapped_env = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        self.reward_num = int(getattr(self.unwrapped_env, "reward_num"))
        self.max_episode_steps = int(getattr(self.unwrapped_env, "max_episode_steps"))
        print(self.device)
        print(self.env.observation_space.shape[0])
        print(self.reward_num)
        self.policy = GaussianPolicy(
            self.env.observation_space.shape[0]+self.reward_num,
            self.env.action_space.shape[0],
            hidden_units=hidden_units).to(self.device)
        self.critic = TwinnedQNetwork(
            self.env.observation_space.shape[0],
            self.env.action_space.shape[0],
            self.reward_num,
            hidden_units=hidden_units).to(self.device)
        self.critic_target = TwinnedQNetwork(
            self.env.observation_space.shape[0],
            self.env.action_space.shape[0],
            self.reward_num,
            hidden_units=hidden_units).to(self.device).eval()

        # copy parameters of the learning network to the target network
        hard_update(self.critic_target, self.critic)
        # disable gradient calculations of the target network
        grad_false(self.critic_target)

        self.policy_optim = Adam(self.policy.parameters(), lr=lr)
        self.q1_optim = Adam(self.critic.Q1.parameters(), lr=lr)
        self.q2_optim = Adam(self.critic.Q2.parameters(), lr=lr)

        if entropy_tuning:
            # Target entropy is -|A|.
            self.target_entropy = -torch.prod(torch.Tensor(
                self.env.action_space.shape).to(self.device)).item()
            # We optimize log(alpha), instead of alpha.
            self.log_alpha = torch.zeros(
                1, requires_grad=True, device=self.device)
            self.alpha = self.log_alpha.exp()
            self.alpha_optim = Adam([self.log_alpha], lr=lr)
        else:
            # fixed alpha
            self.alpha = torch.tensor(ent_coef).to(self.device)

        if per:
            # replay memory with prioritied experience replay
            # See https://github.com/ku2482/rltorch/blob/master/rltorch/memory
            self.memory = PrioritizedMemory(
                memory_size, self.env.observation_space.shape,
                self.env.action_space.shape, self.device, gamma, multi_step,
                alpha=alpha, beta=beta, beta_annealing=beta_annealing)
        else:

            # replay memory without prioritied experience replay
            # See https://github.com/ku2482/rltorch/blob/master/rltorch/memory
            self.memory = MOMultiStepMemory(
                memory_size, self.env.observation_space.shape, self.reward_num,
                self.env.action_space.shape, self.device, gamma, multi_step)

        #Q Replay Buffer
        self.Q_memory = QMemory(buf_num)
        self.cur_p = 0
        self.cur_e = 0
        self.qmem_p = 0
        self.qmem_e = 0

        self.log_dir = log_dir
        self.model_dir = os.path.join(log_dir, 'model')
        self.summary_dir = os.path.join(log_dir, 'summary')
        self.results_dir = results_dir if results_dir is not None else os.path.join(log_dir, 'results')
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
        if not os.path.exists(self.summary_dir):
            os.makedirs(self.summary_dir)
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)

        
        self.monitor = []
        self.tot_t = []
        self.reward_v = []
        PREF_ = load_pref_table(self.reward_num)
        for i in PREF_:
            self.tot_t.append([])
            self.reward_v.append([])

        
        self.set_num = prefer_num # set of ω'
        
        self.steps = 0
        self.learning_steps = 0
        self.episodes = 0
        self.num_steps = num_steps
        self.tau = tau
        self.per = per
        self.batch_size = batch_size
        self.start_steps = start_steps
        self.gamma_n = gamma ** multi_step
        self.entropy_tuning = entropy_tuning
        self.grad_clip = grad_clip
        self.updates_per_step = updates_per_step
        self.log_interval = log_interval
        self.target_update_interval = target_update_interval
        self.eval_interval = eval_interval
        self.save_interval = save_interval
        self.eval_episodes = eval_episodes
        self.comparison_budget = float(comparison_budget)
        self.comparison_action_cost_coef = float(comparison_action_cost_coef)
        self.drift_eval_config = drift_eval_config_from_env(self.comparison_budget)
        self.model_saved_step = model_saved_step
        self._write_test_config()

    def _env_id(self):
        spec = getattr(self.env, "spec", None)
        if spec is not None and getattr(spec, "id", None) is not None:
            return str(spec.id)
        return "unknown"

    def _reset_env(self, seed=None):
        if seed is not None:
            try:
                result = self.env.reset(seed=seed)
            except TypeError:
                if hasattr(self.env, "seed"):
                    self.env.seed(seed)
                result = self.env.reset()
        else:
            result = self.env.reset()

        if isinstance(result, tuple):
            return result[0]
        return result

    def _step_env(self, action):
        transition = self.env.step(action)
        if isinstance(transition, tuple) and len(transition) == 5:
            next_state, reward, terminated, truncated, info = transition
            done = bool(terminated or truncated)
            if truncated and not terminated:
                info = dict(info)
                info.setdefault("TimeLimit.truncated", True)
            return next_state, reward, done, info
        return transition

    def _extract_objectives(self, reward, info):
        info_dict = info if isinstance(info, dict) else {}
        for key in ("obj", "objs", "reward_vector", "vector_reward", "mo_reward"):
            if key in info_dict:
                objectives = np.asarray(info_dict[key], dtype=np.float32).reshape(-1)
                break
        else:
            objectives = np.asarray(reward, dtype=np.float32).reshape(-1)

        if objectives.size != self.reward_num:
            raise ValueError(
                f"Expected reward vector with {self.reward_num} dimensions, got shape {objectives.shape} "
                f"from env '{self._env_id()}'."
            )
        return objectives

    def _extract_step_cost(self, action, info):
        info_dict = info if isinstance(info, dict) else {}
        for key in ("cost", "costs", "constraint", "constraints", "mean_cost"):
            if key not in info_dict:
                continue
            value = np.asarray(info_dict[key], dtype=np.float32)
            return float(value.mean())
        return compute_action_cost(action, self.comparison_action_cost_coef)

    def _seed_env(self, seed):
        if hasattr(self.env.action_space, "seed"):
            self.env.action_space.seed(seed)
        self._reset_env(seed=seed)

    def get_pref(self):
        preference = np.random.rand(self.reward_num)
        preference = preference.astype(np.float32)
        preference /= preference.sum()
        return preference

    def _evaluation_preferences(self):
        return default_preferences(self.reward_num)

    def _test_config_payload(self):
        payload = build_test_config(
            env_id=self._env_id(),
            reward_dim=self.reward_num,
            eval_episodes=self.eval_episodes,
            budget=self.comparison_budget,
        )
        if self.drift_eval_config.enabled:
            payload.update(drift_eval_test_config(self.drift_eval_config))
        return payload

    def _write_test_config(self):
        write_test_config(self.results_dir, self._test_config_payload())

    def _save_eval_result(self, step, preferences, objs, mean_costs, metrics):
        extra = {}
        story_eval = self._evaluate_drift_story(step)
        if story_eval.get("metrics"):
            metrics = dict(metrics)
            metrics.update(story_eval["metrics"])
            extra["story_eval"] = story_eval
        write_eval_result(
            self.results_dir,
            step,
            preferences,
            objs,
            mean_costs,
            self._test_config_payload(),
            metrics,
            extra=extra,
        )

    def _evaluate_drift_story(self, step):
        del step
        if not self.drift_eval_config.enabled or self.drift_eval_config.episodes <= 0:
            return {"metrics": {}, "episodes": []}

        def policy_fn(state, observed_preference, observed_budget):
            del observed_budget
            return self.exploit(state, observed_preference)

        return evaluate_observed_preference_story(
            env=self.env,
            policy_fn=policy_fn,
            reward_dim=int(self.reward_num),
            env_id=self._env_id(),
            seed=self.seed,
            config=self.drift_eval_config,
            action_cost_coef=self.comparison_action_cost_coef,
        )

    def _checkpoint_payload(self):
        payload = {
            "policy": self.policy.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "policy_optim": self.policy_optim.state_dict(),
            "q1_optim": self.q1_optim.state_dict(),
            "q2_optim": self.q2_optim.state_dict(),
            "step": int(self.steps),
            "episodes": int(self.episodes),
            "learning_steps": int(self.learning_steps),
            "config": dict(self.checkpoint_config),
        }
        if self.entropy_tuning:
            payload["log_alpha"] = self.log_alpha.detach().cpu()
            payload["alpha_optim"] = self.alpha_optim.state_dict()
        else:
            payload["alpha"] = float(self.alpha.detach().cpu().item() if torch.is_tensor(self.alpha) else self.alpha)
        return payload

    def _save_checkpoint(self, step):
        torch.save(self._checkpoint_payload(), os.path.join(self.model_dir, f"checkpoint_{int(step)}.pt"))

    def get_objs(self, preferences, eval_episodes=3):
        recovered_objs = np.zeros((len(preferences), self.reward_num), dtype=np.float32)
        recovered_costs = np.zeros((len(preferences),), dtype=np.float32)
        for _ in range(eval_episodes):
            for pref_idx, pref in enumerate(preferences):
                state = self._reset_env()
                total_reward = np.zeros(self.reward_num, dtype=np.float32)
                total_cost = 0.0
                episode_steps = 0
                done = False
                while not done:
                    action = self.exploit(state, pref)
                    next_state, reward, done, info = self._step_env(action)
                    total_reward += self._extract_objectives(reward, info)
                    total_cost += self._extract_step_cost(action, info)
                    state = next_state
                    episode_steps += 1
                recovered_objs[pref_idx] += total_reward
                recovered_costs[pref_idx] += total_cost / max(episode_steps, 1)
        recovered_objs /= max(eval_episodes, 1)
        recovered_costs /= max(eval_episodes, 1)
        return recovered_objs, recovered_costs


    def run(self):
        while True:
            self.train_episode()
            if self.steps > self.num_steps:
                break
        if self.steps % self.eval_interval != 0:
            eval_prefs = self._evaluation_preferences()
            objs, mean_costs = self.get_objs(eval_prefs, eval_episodes=self.eval_episodes)
            np.save(os.path.join(self.summary_dir, 'objs_' + str(self.steps)), objs)
            metrics = summarize_eval(
                returns=objs,
                preferences=eval_prefs,
                mean_costs=mean_costs,
                budget=self.comparison_budget,
                env_id=self._env_id(),
            )
            self._save_eval_result(self.steps, eval_prefs, objs, mean_costs, metrics)
        self._save_checkpoint(self.steps)

    def is_update(self):
        return len(self.memory) > self.batch_size and\
            self.steps >= self.start_steps

    def act(self, state, preference=None):
        if preference is None:
            #rand = random.randint(0, len(PREF)-1)
            #preference = np.array(PREF[rand])
            preference = self.get_pref()
        if self.start_steps > self.steps:
            action = self.env.action_space.sample()
        else:
            action = self.explore(state,preference)
        return action

    def explore(self, state, preference):
        # act with randomness
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        preference = torch.FloatTensor(preference).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action, _, _ = self.policy.sample(state, preference)
        return action.cpu().numpy().reshape(-1)

    def exploit(self, state, preference):
        # act without randomness
 
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        preference = torch.FloatTensor(preference).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _, _, action = self.policy.sample(state, preference)
        return action.cpu().numpy().reshape(-1)

    def calc_current_q(self, states, preference, actions, rewards, next_states, dones):

        curr_q1, curr_q2 = self.critic(states, actions, preference)
        

        return curr_q1, curr_q2

    def calc_target_q(self, states, preference, actions, rewards, next_states, dones):
        with torch.no_grad():
            next_actions, next_entropies, _ = self.policy.sample(next_states, preference)
            next_q1, next_q2 = self.critic_target(next_states, next_actions, preference)           
            
            #We choose argmin_Q (ωTQ)
            w_q1 = torch.einsum('ij,j->i',[next_q1, preference[0] ])
            w_q2 = torch.einsum('ij,j->i',[next_q2, preference[0] ])
            mask = torch.lt(w_q1,w_q2)
            mask = mask.repeat([1,self.reward_num])
            mask = torch.reshape(mask, next_q1.shape)

            minq = torch.where( mask, next_q1, next_q2)
                
            next_q = minq + self.alpha * next_entropies

        target_q = rewards + (1.0 - dones) * self.gamma_n * next_q

        return target_q

    def train_episode(self):
        self.episodes += 1
        episode_reward = np.zeros(self.reward_num, dtype=np.float32)
        episode_steps = 0
        done = False
        state = self._reset_env()

        #Sample preference from prefernence space
        preference = self.get_pref()
        PREF_ = load_pref_table(self.reward_num)
        while not done:
            ## Just fixed
            action = self.act(state, preference)
            #action = self.act(state)
            next_state, reward, done, info = self._step_env(action)
            reward_vec = self._extract_objectives(reward, info)
            self.steps += 1
            episode_steps += 1
            episode_reward += reward_vec

            # ignore done if the agent reach time horizons
            # (set done=True only when the agent fails)
            if episode_steps >= self.max_episode_steps:
                masked_done = False
            else:
                masked_done = done

            if self.per:
                batch = to_batch(
                    state, preference, action, reward_vec, next_state, masked_done,
                    self.device)
     
                with torch.no_grad():
                    curr_q1, curr_q2 = self.calc_current_q(*batch)
                target_q = self.calc_target_q(*batch)
                error = torch.abs(curr_q1 - target_q).item()
                # We need to give true done signal with addition to masked done
                # signal to calculate multi-step rewards.
                self.memory.append(
                    state, preference, action, reward_vec, next_state, masked_done, error,
                    episode_done=done)
            else:
                # We need to give true done signal with addition to masked done
                # signal to calculate multi-step rewards.

                self.memory.append(
                    state, preference, action, reward_vec, next_state, masked_done,
                    episode_done=done)

            if self.is_update():
                for _ in range(self.updates_per_step):
                    self.learn()

            if self.steps % self.eval_interval == 0:
                eval_prefs = self._evaluation_preferences()
                objs, mean_costs = self.get_objs(eval_prefs, eval_episodes=self.eval_episodes)
                np.save(os.path.join(self.summary_dir, 'objs_' + str(self.steps)), objs)
                metrics = summarize_eval(
                    returns=objs,
                    preferences=eval_prefs,
                    mean_costs=mean_costs,
                    budget=self.comparison_budget,
                    env_id=self._env_id(),
                )
                self._save_eval_result(self.steps, eval_prefs, objs, mean_costs, metrics)
            if self.steps % self.save_interval == 0:
                self.save_models(int(self.steps / max(self.model_saved_step, 1)))
                self._save_checkpoint(self.steps)

            state = next_state

        # We log running mean of training rewards.
        # self.train_rewards.append(episode_reward)

        
        print(f'episode: {self.episodes:<4}  '
              f'episode steps: {episode_steps:<4}  '
              f'episode weight: {preference}  '
              f'obj:', episode_reward)

    def learn(self):
        self.learning_steps += 1
        if self.learning_steps % self.target_update_interval == 0:
            soft_update(self.critic_target, self.critic, self.tau)

        if self.learning_steps % self.q_frequency == 0 and self.learning_steps > 20000:
            co = copy.deepcopy(self.critic)
            self.Q_memory.append(co)
        
        if self.per:
            # batch with indices and priority weights
            batch, indices, weights = \
                self.memory.sample(self.batch_size)
        else:
            batch = self.memory.sample(self.batch_size)
            # set priority weights to 1 when we don't use PER.
            weights = 1.


        rand = random.randint(0, len(PREF)-1)
        PREF_SET = []
        # Form preference set W containing the updating preference
        preference = self.get_pref()
        preference = torch.as_tensor(preference, device=self.device, dtype=torch.float32)
        PREF_SET.append(preference)
        for _ in range(self.set_num-1):
            p = self.get_pref()
            p = torch.as_tensor(p, device=self.device, dtype=torch.float32)
            PREF_SET.append(p)

               
        
        q1_loss, q2_loss, errors, mean_q1, mean_q2 =\
            self.calc_critic_loss(batch, weights, preference, PREF_SET)

        update_params(
            self.q1_optim, self.critic.Q1, q1_loss, self.grad_clip)
        update_params(
            self.q2_optim, self.critic.Q2, q2_loss, self.grad_clip)

        policy_loss, entropies = self.calc_policy_loss(batch, weights, preference, PREF_SET)
        update_params(
            self.policy_optim, self.policy, policy_loss, self.grad_clip)

        if self.entropy_tuning:
            entropy_loss = self.calc_entropy_loss(entropies, weights)
            update_params(self.alpha_optim, None, entropy_loss)
            self.alpha = self.log_alpha.exp()
        if self.per:
            # update priority weights
            self.memory.update_priority(indices, errors.cpu().numpy())
        
        self.QM.update(self.steps, self.cur_p, self.cur_e, self.qmem_p, self.qmem_e)
    def calc_critic_loss(self, batch, weights, preference, PREF):
        

        states, _, actions, rewards, next_states, dones = batch

        q1_losses = []
        q2_losses = []
        errorses = []
        mean_q1s = []
        mean_q2s = []

        
        D_pref = preference.repeat(self.batch_size,1)

        curr_q1, curr_q2 = self.calc_current_q(states, D_pref, actions, rewards, next_states, dones)
        
    
        target_q = self.calc_target_q(states, D_pref, actions, rewards, next_states, dones)

        # TD errors for updating priority weights
        errors = torch.abs(curr_q1.detach() - target_q)
        # We log means of Q to monitor training.
        mean_q1 = curr_q1.detach().mean().item()
        mean_q2 = curr_q2.detach().mean().item()
      

        # Critic loss is mean squared TD errors with priority weights.
        q1_loss = torch.mean(torch.tensordot((curr_q1 - target_q).pow(2), preference,dims=1) * weights)
        q2_loss = torch.mean(torch.tensordot((curr_q2 - target_q).pow(2), preference,dims=1) * weights)

        return q1_loss, q2_loss, errors, mean_q1, mean_q2

    def calc_policy_loss(self, batch, weights, preference, PREF):
        start = time.time()
        states, _, actions, rewards, next_states, dones = batch
        preference_batch = preference.repeat(self.batch_size, 1)
        sampled_action, entropy, _ = self.policy.sample(states, preference_batch)
        entropy = entropy.reshape(-1)
        losses = []

        c_cnt = 0
        for a, c in enumerate([ self.critic]+self.Q_memory.sample() ): # Use critic from Q Replay Buffer
            for b, i in enumerate(PREF): #Get Q from preference set W
                p_batch = torch.as_tensor(i, device=self.device, dtype=torch.float32).view(1, -1).repeat(self.batch_size, 1)
                '''
                if a == 0 and b == 0:
                    e = entropy
                '''
                q1, q2 = c(states, sampled_action, p_batch)
                
                q1 = torch.tensordot(q1, preference, dims = 1)
                q2 = torch.tensordot(q2, preference, dims = 1)
                q = torch.min(q1, q2)
                
                l = - q - self.alpha * entropy
                losses.append(l)

        losses = torch.stack(losses, dim = 1)
        policy_loss, idx =  torch.min(losses, 1)
        policy_loss = torch.mean(policy_loss)

        
        sampled_action, entropy, _ = self.policy.sample(states, preference_batch)

        return policy_loss, entropy

    def calc_entropy_loss(self, entropy, weights):
        # Intuitively, we increse alpha when entropy is less than target
        # entropy, vice versa.
        entropy_loss = -torch.mean(
            self.log_alpha * (self.target_entropy - entropy).detach()
            * weights)
        return entropy_loss

    def evaluate_(self, preference, ind):
        episodes = 10
        returns = np.empty((episodes,self.reward_num))
        preference = np.array(preference)
        for i in range(episodes):
            state = self._reset_env()
            episode_reward = np.zeros(self.reward_num)
            done = False
            trace = []
            actions = []
            while not done:
                action = self.exploit(state,preference )
                trace.append(list(state))
                actions.append(list(action))
                next_state, reward, done, info = self._step_env(action)
                episode_reward += self._extract_objectives(reward, info)
                state = next_state

            returns[i] = episode_reward
            print(episode_reward)
        mean_return = np.mean(returns, axis=0)
        
        batch = self.memory.sample(self.batch_size) 
        p = torch.tensor(preference ,device = self.device, dtype=torch.float32)
        with torch.no_grad():
            q1_loss, q2_loss, errors, mean_q1, mean_q2 =\
                            self.calc_critic_loss(batch, 1, p, 0)
        #monitor.update(self.steps/self.eval_interval, np.dot(preference,mean_return), *mean_return, q1_loss.mean().item())


        path = os.path.join(self.log_dir, 'summary')
        tot_path = os.path.join(path, f'{ind}total_log.npy')
        reward_path = os.path.join(path, f'{ind}reward_log.npy')
        self.tot_t[ind].append( np.dot(preference, mean_return) )
        self.reward_v[ind].append(mean_return)

        np.save(tot_path, np.array(self.tot_t[ind]) )
        np.save(reward_path, np.array(self.reward_v[ind]) )

        print('-' * 60)
        print(f'preference ', preference,
              f'Num steps: {self.steps:<5}  '
              f'reward:', mean_return)
        print('-' * 60)

    def evaluate(self, preference, monitor, ind):
        episodes = 10
        returns = np.empty((episodes,self.reward_num))
        preference = np.array(preference)
        for i in range(episodes):
            state = self._reset_env()
            episode_reward = np.zeros(self.reward_num)
            done = False
            trace = []
            actions = []
            while not done:
                action = self.exploit(state,preference )
                trace.append(list(state))
                actions.append(list(action))
                next_state, reward, done, info = self._step_env(action)
                episode_reward += self._extract_objectives(reward, info)
                state = next_state

            returns[i] = episode_reward
            print(episode_reward)
        mean_return = np.mean(returns, axis=0)
        
        batch = self.memory.sample(self.batch_size) 
        p = torch.tensor(preference ,device = self.device, dtype=torch.float32)
        with torch.no_grad():
            q1_loss, q2_loss, errors, mean_q1, mean_q2 =\
                            self.calc_critic_loss(batch, 1, p, 0)
        #monitor.update(self.steps/self.eval_interval, np.dot(preference,mean_return), *mean_return, q1_loss.mean().item())


        path = os.path.join(self.log_dir, 'summary')
        tot_path = os.path.join(path, f'{p_name[ind]}total_log.npy')
        reward_path = os.path.join(path, f'{p_name[ind]}reward_log.npy')
        self.tot_t[ind].append( np.dot(preference, mean_return) )
        self.reward_v[ind].append(mean_return)

        np.save(tot_path, np.array(self.tot_t[ind]) )
        np.save(reward_path, np.array(self.reward_v[ind]) )

        print('-' * 60)
        print(f'preference ', preference,
              f'Num steps: {self.steps:<5}  '
              f'reward:', mean_return)
        print('-' * 60)

    def save_models(self, num):
        self.policy.save(os.path.join(self.model_dir, 'policy_'+str(num)+'.pth'))
        self.critic.save(os.path.join(self.model_dir, 'critic_'+str(num)+'.pth'))
        self.critic_target.save(
            os.path.join(self.model_dir, 'critic_target.pth'))

    def __del__(self):
        #self.writer.close()
        if hasattr(self, "env") and self.env is not None:
            self.env.close()
