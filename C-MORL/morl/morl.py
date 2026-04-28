import os, sys
from pathlib import Path

import environments

# import python packages
import time
from copy import deepcopy

# import third-party packages
import numpy as np
import torch
import torch.optim as optim
from multiprocessing import Process, Queue, Event
import pickle

# import our packages
from scalarization_methods import WeightedSumScalarization
from sample import Sample
from task import Task
from ep import EP
from utils import generate_weights_batch_dfs, print_info, generate_w_batch_test, compute_eu, compute_sparsity
from warm_up import initialize_warm_up_batch
from mopg import MOPG_worker, Extension_worker

from pymoo.indicators.hv import HV
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from comparison.common import (
    build_test_config,
    default_preferences,
    write_eval_result,
    write_test_config,
)
from comparison_eval import build_archive_eval_payload

def eval(eval_sample, ref, obj_num, eval_delta_weight):
    perf_ind = HV(ref_point=-ref)
    preferences = generate_w_batch_test(obj_num, eval_delta_weight)
    hv = perf_ind.do(-eval_sample)
    eu = compute_eu(eval_sample, preferences)
    sp = compute_sparsity(eval_sample)
    return hv, eu, sp


def comparison_output_dir(args):
    return os.path.join(args.save_dir, "results")


def comparison_test_config(args):
    return build_test_config(
        env_id=args.env_name,
        reward_dim=int(args.obj_num),
        eval_episodes=int(args.eval_num),
        budget=float(args.comparison_budget),
    )


def comparison_step_from_iteration(args, iteration):
    extension_steps = (
        int(iteration)
        * int(args.num_select)
        * int(args.num_steps)
        * int(args.obj_num)
        * int(args.num_processes)
    )
    return min(int(args.num_time_steps), int(args.num_init_steps) + extension_steps)


def comparison_eval_interval(args):
    return max(0, int(getattr(args, "comparison_eval_interval", 0) or 0))


def comparison_uses_interval_exports(args):
    return comparison_eval_interval(args) > 0


def write_comparison_snapshot(args, obj_batch, sample_batch, step, stage, source_step=None):
    archive_returns = np.asarray(obj_batch, dtype=np.float32).reshape(-1, int(args.obj_num))
    archive_mean_costs = np.asarray(
        [float(getattr(sample, "cost", 0.0)) for sample in sample_batch],
        dtype=np.float32,
    )
    preferences = default_preferences(int(args.obj_num))
    test_config = comparison_test_config(args)
    output_dir = comparison_output_dir(args)
    write_test_config(output_dir, test_config)
    eval_payload = build_archive_eval_payload(
        archive_returns=archive_returns,
        archive_mean_costs=archive_mean_costs,
        preferences=preferences,
        budget=float(args.comparison_budget),
        env_id=args.env_name,
    )
    write_eval_result(
        output_dir,
        int(step),
        preferences,
        eval_payload["returns"],
        eval_payload["mean_costs"],
        test_config,
        eval_payload["metrics"],
        extra={
            "stage": stage,
            "source_step": int(step if source_step is None else source_step),
            **eval_payload["extra"],
        },
    )


def flush_interval_comparison_snapshots(args, obj_batch, sample_batch, actual_step, stage):
    interval = comparison_eval_interval(args)
    if interval <= 0:
        return
    capped_step = min(int(args.num_time_steps), max(0, int(actual_step)))
    next_step = int(getattr(args, "_comparison_next_export_step", interval))
    while next_step <= capped_step:
        write_comparison_snapshot(
            args,
            obj_batch,
            sample_batch,
            next_step,
            stage,
            source_step=capped_step,
        )
        next_step += interval
    args._comparison_next_export_step = next_step

def run(args):

    # --------------------> Preparation <-------------------- #
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    use_cuda = bool(getattr(args, "cuda", False)) and torch.cuda.is_available()
    device = torch.device(f"cuda:{getattr(args, 'cuda_device', 0)}" if use_cuda else "cpu")
    os.environ["PYTHONHASHSEED"] = str(args.seed)

    start_time = time.time()
    write_test_config(comparison_output_dir(args), comparison_test_config(args))
    args._comparison_next_export_step = comparison_eval_interval(args) or None
    args._comparison_last_actual_step = 0

    # initialize ep and population and opt_graph
    ref = np.array(args.ref_point)
    ep = EP(ref, args.num_select, args.policy_buffer)
    
    # Construct tasks for warm up
    selected_batch, scalarization_batch = initialize_warm_up_batch(args, device)
    
    print_info('\n------------------------------- Initialization Stage -------------------------------')    

    # --------------------> RL Optimization <-------------------- #
    # compose task for each selected solution
    iteration = 0
    task_batch = []
    for solutions, scalarization in \
            zip(selected_batch, scalarization_batch):
        task_batch.append(Task(solutions, scalarization)) # each task is a (policy, weight) pair
        
    # Compute update steps for initialization
    num_update = int(args.num_init_steps // len(task_batch) // args.num_steps // args.num_processes)

    # run MOPG for each task in parallel
    processes = []
    results_queue = Queue()
    done_event = Event()
        
    for task_id, task in enumerate(task_batch):
        p = Process(target = MOPG_worker, \
            args = (args, task_id, task, device, iteration, num_update, start_time, results_queue, done_event))
        p.start()
        processes.append(p)
                                                        
    # collect MOPG results for offsprings and insert objs into objs buffer
    all_offspring_batch = [[] for _ in range(len(processes))]
    cnt_done_workers = 0
    while cnt_done_workers < len(processes):
        rl_results = results_queue.get()
        task_id, offsprings = rl_results['task_id'], rl_results['offspring_batch']
        for sample in offsprings:
            all_offspring_batch[task_id].append(Sample.copy_from(sample))
        if rl_results['done']:
            cnt_done_workers += 1
        
    # put all intermidiate policies into all_sample_batch for EP update
    all_sample_batch = [] 
    for task_id in range(len(processes)):
        offsprings = all_offspring_batch[task_id]
        for i, sample in enumerate(offsprings):
            all_sample_batch.append(sample)

    done_event.set()
    iteration += num_update

    # -----------------------> Update EP <----------------------- #
    # update EP and population
    ep.update(all_sample_batch)
    all_sample_batch = []

    # ------------------- > Task Selection <--------------------- #
    selected_batch = ep.selected_batch
        
    print_info('Selected Tasks:')
    for i in range(len(selected_batch)):
        print_info('objs = {}'.format(selected_batch[i].objs))
        
    # save
    obj_array = np.array(ep.obj_batch)
    hv, eu, sp = eval(obj_array, ref, args.obj_num, args.eval_delta_weight)
    print(f"Hyper Volume: {hv:.4f}, Expected Utility: {eu:.4f}, Sparsity: {sp:.4f}")
    
    # ----------------------> Save Results <---------------------- #
    # save ep
    ep_dir = os.path.join(args.save_dir, 'init', 'ep')
    os.makedirs(ep_dir, exist_ok = True)
    with open(os.path.join(ep_dir, 'objs.txt'), 'w') as fp:
        for obj in ep.obj_batch:
            fp.write(('{:5f}' + (args.obj_num - 1) * ',{:5f}' + '\n').format(*obj))
    with open(os.path.join(ep_dir, 'costs.txt'), 'w') as fp:
        for sample in ep.sample_batch:
            fp.write('{:5f}\n'.format(float(getattr(sample, 'cost', 0.0))))
    
    # save selections
    selected_dir = os.path.join(args.save_dir, 'init', 'solutions')
    os.makedirs(selected_dir, exist_ok = True)
    with open(os.path.join(selected_dir, 'solutions.txt'), 'w') as fp:
        for solutions in selected_batch:
            fp.write(('{:5f}' + (args.obj_num - 1) * ',{:5f}' + '\n').format(*(solutions.objs)))
    with open(os.path.join(selected_dir, 'weights.txt'), 'w') as fp:
        for scalarization in scalarization_batch:
            fp.write(('{:5f}' + (args.obj_num - 1) * ',{:5f}' + '\n').format(*(scalarization.weights)))
    write_comparison_snapshot(
        args,
        ep.obj_batch,
        ep.sample_batch,
        int(args.num_init_steps),
        "init",
    ) if not comparison_uses_interval_exports(args) else None
    args._comparison_last_actual_step = min(int(args.num_time_steps), int(args.num_init_steps))
    flush_interval_comparison_snapshots(
        args,
        ep.obj_batch,
        ep.sample_batch,
        args._comparison_last_actual_step,
        "init",
    )
    

    print_info('\n------------------------------- Extension Stage -------------------------------') 
    
    total_num_update = int(
        (args.num_time_steps - args.num_init_steps)
        // args.num_select
        // args.num_steps
        // args.obj_num
        // args.num_processes
    )
    beta = args.beta
    iteration = 0

    while iteration < total_num_update:
        if len(selected_batch) == 0:
            print_info("No selected tasks remain. Ending extension early.")
            break
        extension_start_time = time.time()
        num_update = min(args.update_iter, total_num_update - iteration)
        if num_update <= 0:
            break
        print(f"Starting the extension from iteration {iteration} to {iteration+num_update}.")

        # run MOPG for each task in parallel
        processes = []
        results_queue = Queue()
        done_event = Event()
            
        for sample_id, sample in enumerate(selected_batch):
            p = Process(target = Extension_worker, \
                args = (args, sample_id, sample, device, iteration, num_update, extension_start_time, results_queue, done_event))
            p.start()
            processes.append(p)

        # collect MOPG results for offsprings and insert objs into objs buffer
        all_offspring_batch = [[] for _ in range(len(processes))]
        cnt_done_workers = 0
        while cnt_done_workers < len(processes):
            rl_results = results_queue.get()
            task_id, offsprings = rl_results['task_id'], rl_results['offspring_batch']
            for sample in offsprings:
                all_offspring_batch[task_id].append(Sample.copy_from(sample))
            if rl_results['done']:
                cnt_done_workers += 1

        # put all intermidiate policies into all_sample_batch for EP update
        # all_sample_batch = [] 
        # store the last policy for each optimization weight for RA
        last_offspring_batch = [None] * len(processes) 
        # only the policies with iteration % update_iter = 0 are inserted into offspring_batch for population update
        # after warm-up stage, it's equivalent to the last_offspring_batch
        offspring_batch = [] 
        for task_id in range(len(processes)):
            offsprings = all_offspring_batch[task_id]
            #prev_node_id = task_batch[task_id].sample.optgraph_id
            #opt_weights = deepcopy(task_batch[task_id].scalarization.weights).detach().numpy()
            for i, sample in enumerate(offsprings):
                all_sample_batch.append(sample)
                if (i + 1) % args.update_iter == 0:
                    #prev_node_id = opt_graph.insert(opt_weights, deepcopy(sample.objs), prev_node_id)
                    #sample.optgraph_id = prev_node_id
                    offspring_batch.append(sample)
            last_offspring_batch[task_id] = offsprings[-1]

        done_event.set()
        iteration += num_update

        # -----------------------> Update EP <----------------------- #
        # update EP and population
        ep.update(all_sample_batch)
        all_sample_batch = []

        # ------------------- > Task Selection <--------------------- #
        selected_batch = ep.selected_batch
        print_info('Selected Tasks:')
        for i in range(len(selected_batch)):
            print_info('objs = {}'.format(selected_batch[i].objs))

        # save
        reward_list_array = np.array(ep.obj_batch)
        hv, eu, sp = eval(reward_list_array, ref, args.obj_num, args.eval_delta_weight)
        print(f"Hyper Volume: {hv:.4f}, Expected Utility: {eu:.4f}, Sparsity: {sp:.4f}")

        # ----------------------> Save Results <---------------------- #
        # save ep
        ep_dir = os.path.join(args.save_dir, str(iteration), 'ep')
        os.makedirs(ep_dir, exist_ok = True)
        with open(os.path.join(ep_dir, 'objs.txt'), 'w') as fp:
            for obj in ep.obj_batch:
                fp.write(('{:5f}' + (args.obj_num - 1) * ',{:5f}' + '\n').format(*obj))
        with open(os.path.join(ep_dir, 'costs.txt'), 'w') as fp:
            for sample in ep.sample_batch:
                fp.write('{:5f}\n'.format(float(getattr(sample, 'cost', 0.0))))

        # save selected solutions
        selected_dir = os.path.join(args.save_dir, str(iteration), 'solutions')
        os.makedirs(selected_dir, exist_ok = True)
        with open(os.path.join(selected_dir, 'solutions.txt'), 'w') as fp:
            for solutions in selected_batch:
                fp.write(('{:5f}' + (args.obj_num - 1) * ',{:5f}' + '\n').format(*(solutions.objs)))
        with open(os.path.join(selected_dir, 'weights.txt'), 'w') as fp:
            for scalarization in scalarization_batch:
                fp.write(('{:5f}' + (args.obj_num - 1) * ',{:5f}' + '\n').format(*(scalarization.weights)))
        current_step = comparison_step_from_iteration(args, iteration)
        args._comparison_last_actual_step = current_step
        if comparison_uses_interval_exports(args):
            flush_interval_comparison_snapshots(
                args,
                ep.obj_batch,
                ep.sample_batch,
                current_step,
                "extension",
            )
        else:
            write_comparison_snapshot(
                args,
                ep.obj_batch,
                ep.sample_batch,
                current_step,
                "extension",
            )
        if len(selected_batch) == 0:
            print_info("No selected tasks remain after the latest update. Ending extension early.")
            break
        
    end_time = time.time()
    print('total time:', end_time - start_time)
    
     # ----------------------> Save Final Model <---------------------- 

    os.makedirs(os.path.join(args.save_dir, 'final'), exist_ok = True)

    # save ep policies & env_params
    for i, sample in enumerate(ep.sample_batch):
        torch.save(sample.actor_critic.state_dict(), os.path.join(args.save_dir, 'final', 'EP_policy_{}.pt'.format(i)))
        with open(os.path.join(args.save_dir, 'final', 'EP_env_params_{}.pkl'.format(i)), 'wb') as fp:
            pickle.dump(sample.env_params, fp)
    
    # save all ep objectives
    with open(os.path.join(args.save_dir, 'final', 'objs.txt'), 'w') as fp:
        for i, obj in enumerate(ep.obj_batch):
            fp.write(('{:5f}' + (args.obj_num - 1) * ',{:5f}' + '\n').format(*(obj)))
    with open(os.path.join(args.save_dir, 'final', 'costs.txt'), 'w') as fp:
        for sample in ep.sample_batch:
            fp.write('{:5f}\n'.format(float(getattr(sample, 'cost', 0.0))))
    if comparison_uses_interval_exports(args):
        flush_interval_comparison_snapshots(
            args,
            ep.obj_batch,
            ep.sample_batch,
            getattr(args, "_comparison_last_actual_step", 0),
            "final",
        )
    else:
        write_comparison_snapshot(
            args,
            ep.obj_batch,
            ep.sample_batch,
            int(args.num_time_steps),
            "final",
        )

    # save all ep env_params
    if args.obj_rms:
        with open(os.path.join(args.save_dir, 'final', 'env_params.txt'), 'w') as fp:
            for sample in ep.sample_batch:
                fp.write('obj_rms: mean: {} var: {}\n'.format(sample.env_params['obj_rms'].mean, sample.env_params['obj_rms'].var))
