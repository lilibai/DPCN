import os

import numpy as np
import torch
# import wandb

from alg_parameters import *
from episodic_buffer import EpisodicBuffer
from mapf_gym import MAPFEnv
from model import Model
from util import reset_env, make_gif, set_global_seeds
import time
from pointer_model2 import PointerModel

NUM_TIMES = 200
CASE = [[256, 120, 0],[256, 120, 0.15],[256, 120, 0.3]]
set_global_seeds(SetupParameters.SEED)


def one_step(env0, actions, model0, ps, one_episode_perf, obs, global_state):
    obs, vector, reward, done, _, on_goal, _, _, _, _, _, max_on_goal, num_collide, _, \
        modify_actions, _, _, _, _, _, _, _, conflict_num = env0.joint_step(
        actions, one_episode_perf['episode_len'], 'ID_order', ps, obs, global_state)

    one_episode_perf['collide'] += num_collide
    vector[:, :, -1] = modify_actions
    one_episode_perf['episode_len'] += 1
    return reward, obs, vector, done, one_episode_perf, max_on_goal, on_goal, conflict_num


def mul_one_step(env0, actions, model0, ps, one_episode_perf, obs, global_state):
    obs, vector, reward, done, on_goal, max_on_goal, num_collide, modify_actions, conflict_num = env0.mul_joint_step(
        actions, one_episode_perf['episode_len'], model0, ps, obs, global_state)
    one_episode_perf['collide'] += num_collide
    vector[:, :, -1] = modify_actions
    one_episode_perf['episode_len'] += 1
    return reward, obs, vector, done, one_episode_perf, max_on_goal, on_goal, conflict_num


def evaluate(eval_env, model0, ptr_model, device, episodic_buffer0, num_agent, save_gif0, CASE_ID=0):
    """Evaluate Model."""
    one_episode_perf = {'episode_len': 0, 'max_goals': 0, 'collide': 0, 'success_rate': 0}
    episode_frames = []

    done, _, obs, vector, _ = reset_env(eval_env, num_agent)

    episodic_buffer0.reset(2e6, num_agent)
    new_xy = eval_env.get_positions()
    episodic_buffer0.batch_add(new_xy)

    message = torch.zeros((1, num_agent, NetParameters.NET_SIZE)).to(torch.device('cpu'))
    hidden_state = (torch.zeros((num_agent, NetParameters.NET_SIZE // 2)).to(device),
                    torch.zeros((num_agent, NetParameters.NET_SIZE // 2)).to(device))

    if save_gif0:
        episode_frames.append(eval_env._render(mode='rgb_array', screen_width=900, screen_height=900))

    while not done:
        actions, hidden_state, v_all, ps, message, global_state = model0.final_evaluate(obs, vector, hidden_state,
                                                                                        message, num_agent,
                                                                                        greedy=False)

        # def one_step(env0, actions, model0, ps, one_episode_perf, obs, global_state):
        rewards, obs, vector, done, one_episode_perf, max_on_goals, on_goal, _ = one_step(eval_env, actions, ptr_model,
                                                                                          ps,
                                                                                          one_episode_perf, obs,
                                                                                          global_state)
        new_xy = eval_env.get_positions()
        processed_rewards, _, intrinsic_reward, min_dist = episodic_buffer0.if_reward(new_xy, rewards, done, on_goal)

        vector[:, :, 3] = rewards
        vector[:, :, 4] = intrinsic_reward
        vector[:, :, 5] = min_dist

        if save_gif0:
            episode_frames.append(eval_env._render(mode='rgb_array', screen_width=900, screen_height=900))

        if done:
            if one_episode_perf['episode_len'] < EnvParameters.EPISODE_LEN - 1:
                one_episode_perf['success_rate'] = 1
                # print("1111")

            one_episode_perf['max_goals'] = max_on_goals
            one_episode_perf['collide'] = one_episode_perf['collide'] / (
                    (one_episode_perf['episode_len'] + 1) * num_agent)
            if save_gif0:
                if not os.path.exists(RecordingParameters.GIFS_PATH):
                    os.makedirs(RecordingParameters.GIFS_PATH)
                images = np.array(episode_frames)
                make_gif(images, '{}/evaluation--{}-{}.gif'.format(
                    RecordingParameters.GIFS_PATH, num_agent, CASE_ID))

    return one_episode_perf


def mul_evaluate(eval_env, model0, ptr_model, device, episodic_buffer0, num_agent, save_gif0, CASE_ID=0):
    """Evaluate Model."""
    one_episode_perf = {'episode_len': 0, 'max_goals': 0, 'collide': 0, 'success_rate': 0,}
    episode_frames = []
    conflict_rate = 0
    done, _, obs, vector, _ = reset_env(eval_env, num_agent)
    episodic_buffer0.reset(2e6, num_agent)
    new_xy = eval_env.get_positions()
    episodic_buffer0.batch_add(new_xy)

    message = torch.zeros((1, num_agent, NetParameters.NET_SIZE)).to(torch.device('cpu'))
    hidden_state = (torch.zeros((num_agent, NetParameters.NET_SIZE // 2)).to(device),
                    torch.zeros((num_agent, NetParameters.NET_SIZE // 2)).to(device))

    if save_gif0:
        episode_frames.append(eval_env._render(mode='rgb_array', screen_width=900, screen_height=900))
    start_time = time.time()
    while not done:
        actions, hidden_state, v_all, ps, message, global_state = model0.final_evaluate(obs, vector, hidden_state,
                                                                                        message, num_agent,
                                                                                        greedy=False)

        # def one_step(env0, actions, model0, ps, one_episode_perf, obs, global_state):
        rewards, obs, vector, done, one_episode_perf, max_on_goals, on_goal, conflict_num = mul_one_step(eval_env,
                                                                                                         actions,
                                                                                                         ptr_model, ps,
                                                                                                         one_episode_perf,
                                                                                                         obs,
                                                                                                         global_state)
        conflict_rate += conflict_num
        new_xy = eval_env.get_positions()
        processed_rewards, _, intrinsic_reward, min_dist = episodic_buffer0.if_reward(new_xy, rewards, done, on_goal)

        vector[:, :, 3] = rewards
        vector[:, :, 4] = intrinsic_reward
        vector[:, :, 5] = min_dist

        if save_gif0:
            episode_frames.append(eval_env._render(mode='rgb_array', screen_width=900, screen_height=900))

        if done:
            end_time = time.time()
            if one_episode_perf['episode_len'] < EnvParameters.EPISODE_LEN - 1:
                one_episode_perf['success_rate'] = 1
            #
            #     # print("*****")
            # else:
            #     # print("0000")
            one_episode_perf['max_goals'] = max_on_goals
            one_episode_perf['collide'] = one_episode_perf['collide'] / (
                    one_episode_perf['episode_len'] * num_agent)
            conflict_rate = conflict_rate / ((one_episode_perf['episode_len'] + 1) * num_agent) * 100
            if save_gif0:
                if not os.path.exists(RecordingParameters.GIFS_PATH):
                    os.makedirs(RecordingParameters.GIFS_PATH)
                images = np.array(episode_frames)
                make_gif(images, '{}/evaluation--{}-{}.gif'.format(
                    RecordingParameters.GIFS_PATH, num_agent, CASE_ID))

    return one_episode_perf, end_time - start_time, conflict_rate, env.cost


if __name__ == "__main__":
    # download trained model0
    model_path = './trained-model'
    path_checkpoint = model_path + "/net_checkpoint.pkl"
    model = Model(0, torch.device('cpu'))
    model.network.load_state_dict(torch.load(path_checkpoint)['model'])
    ptr_model = PointerModel(torch.device('cpu'))
    ptr_model.ptr_network.load_state_dict(torch.load(path_checkpoint)['ptr_model'])

    save_gif = False

    for k in CASE:
        # remember to modify the corresponding code (size,prob) in the 'mapf_gym.py'
        env = MAPFEnv(num_agents=k[0], size=k[1], prob=k[2])
        episodic_buffer = EpisodicBuffer(2e6, k[0])

        all_perf_dict = {'episode_len': [], 'max_goals': [], 'collide': [], 'success_rate': []}
        all_perf_dict_std = {'episode_len': [], 'max_goals': [], 'collide': []}
        print('agent: {}, world: {}, obstacle: {}'.format(k[0], k[1], k[2]))
        Time = []
        conflict_rate = []
        Cost=[]
        for j in range(NUM_TIMES):
            eval_performance_dict, times, conflict, cost = mul_evaluate(env, model, ptr_model, torch.device('cpu'),
                                                                  episodic_buffer, k[0], save_gif, j)
            save_gif = False # here we only record gif once
            if j % 20 == 0:
                print(j)
            for i in eval_performance_dict.keys():  # for one episode
                if i == 'episode_len':
                    if eval_performance_dict['success_rate'] == 1:
                        all_perf_dict[i].append(eval_performance_dict[i])  # only record success episode
                    else:
                        continue
                else:
                    all_perf_dict[i].append(eval_performance_dict[i])
            Time.append(times)
            Cost.append(cost)
            conflict_rate.append(conflict)
        with open('large-agent-data.txt', 'a') as fd:
            print('agent: {}, world: {}, obstacle: {}'.format(k[0], k[1], k[2]), file=fd)
            print('episode length: {}'.format(all_perf_dict['episode_len']), file=fd)
            print('solution time: {}'.format(Time, 4), file=fd)
            print('success rate:{}'.format(all_perf_dict['success_rate']), file=fd)
            print('sum of cost:{}'.format(Cost), file=fd)

        for i in all_perf_dict.keys():  # for all episodes
            if i != 'success_rate':
                all_perf_dict_std[i] = np.std(all_perf_dict[i])
            all_perf_dict[i] = np.nanmean(all_perf_dict[i])
        time_std = np.std(Time)
        time_mean = np.nanmean(Time)
        conflict_std = np.std(conflict_rate)
        conflict_mean = np.nanmean(conflict_rate)
        cost_mean = np.nanmean(Cost)
        cost_std = np.std(Cost)
        print('EL: {}, MR: {}, CO: {},SR:{}'.format(round(all_perf_dict['episode_len'], 2),
                                                    round(all_perf_dict['max_goals'], 2),
                                                    round(all_perf_dict['collide'] * 100, 4),
                                                    all_perf_dict['success_rate'] * 100))
        print('EL_STD: {}, MR_STD: {}, CO_STD: {}'.format(round(all_perf_dict_std['episode_len'], 2),
                                                          round(all_perf_dict_std['max_goals'], 4),
                                                          round(all_perf_dict_std['collide'] * 100, 2)))
        print('***************************************************************************-')
        with open('large-agent-result.txt', 'a') as f:
            print('agent: {}, world: {}, obstacle: {}'.format(k[0], k[1], k[2]), file=f)
            print('EL: {}, MR: {}, CO: {},SR:{}, time:{}, CR:{}, Cost:{}'.format(round(all_perf_dict['episode_len'], 2),
                                                                        round(all_perf_dict['max_goals'], 2),
                                                                        round(all_perf_dict['collide'] * 100, 4),
                                                                        all_perf_dict['success_rate'] * 100,
                                                                        round(time_mean, 5), round(conflict_mean, 4),
                                                                        round(cost_mean, 2)), file=f)
            print('EL_STD: {}, MR_STD: {}, CO_STD: {}， time_STD:{}, CR_STD:{}, Cost_STD:{}'.format(
                round(all_perf_dict_std['episode_len'], 2),
                round(all_perf_dict_std['max_goals'], 2),round(all_perf_dict_std['collide'] * 100, 4),
                round(time_std, 5), round(conflict_std, 4),round(cost_std, 2)), file=f)
            print('*****************************************************************************', file=f)

    print('finished')
