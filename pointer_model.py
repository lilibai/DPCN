import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp.autocast_mode import autocast
from torch.cuda.amp.grad_scaler import GradScaler

from alg_parameters import *
from pointer_net import PointerNet


class PointerModel(object):
    """model0 of agents"""

    def __init__(self, device, global_model=False):
        """initialization"""
        self.device = device
        self.ptr_network = PointerNet().to(device)  # neural network
        if global_model:
            self.ptr_optimizer = optim.Adam(self.ptr_network.parameters(), lr=TrainingParameters.lr)
            # self.multi_gpu_net = torch.nn.DataParallel(self.network)  # training on multiple GPU
            self.net_scaler = GradScaler()  # automatic mixed precision
    def set_weights(self, weights):
        """load global weights to local models"""
        self.ptr_network.load_state_dict(weights)

    def perf_weight(self, obs, global_state, action, mask):
        obs = torch.from_numpy(obs).to(self.device)
        global_state = torch.from_numpy(global_state).to(self.device)
        action = torch.from_numpy(action).to(self.device)
        mask = torch.from_numpy(mask).to(torch.bool).to(self.device)
        prob = self.ptr_network(obs, global_state, action, mask)
        return prob

    def train(self, conflict_obs, conflict_actions, global_state, conflict_masks, conflict_move_index, discount_rewards, thread_num):
        self.ptr_optimizer.zero_grad()
        SN_loss = torch.zeros((1,1), dtype=torch.float32).to(self.device)
        with autocast():
            for i in range(thread_num):
                obs = torch.Tensor(conflict_obs[i]).to(self.device)  # 96 5 8 3 3
                global_states = torch.Tensor(global_state[i]).to(self.device)  # 96 8 512
                actions = torch.Tensor(conflict_actions[i]).to(self.device)  # 96 5
                conflict_mask = torch.Tensor(conflict_masks[i]).to(self.device).to(torch.bool)  # 96 5
                discount_reward = torch.Tensor(discount_rewards[i]).to(self.device).view(-1, 1)  # (96,1)
                move_agent_index = torch.Tensor(conflict_move_index[i]).to(self.device).view(-1, 1).to(torch.int64)
                weight = self.ptr_network(obs, global_states, actions, conflict_mask)
                weight = weight.view(-1,5)
                prob = weight.gather(-1, move_agent_index)

                SN_loss += (torch.sum(-torch.log(prob+(1e-8))) * discount_reward).view(1,1)
            SN_loss = SN_loss/thread_num
            # SN_loss = torch.stack(-torch.log(prob + (1e-8)) * discount_rewards, dim=0).sum()
            SN_loss.backward()
            SN_grad_norm = torch.nn.utils.clip_grad_norm_(self.ptr_network.parameters(),
                                                          TrainingParameters.MAX_GRAD_NORM)
            self.ptr_optimizer.step()
        # self.net_scaler.scale(SN_loss).backward()
        # self.net_scaler.unscale_(self.ptr_optimizer)
        # SN_grad_norm = torch.nn.utils.clip_grad_norm_(self.ptr_network.parameters(),
        #                                               TrainingParameters.MAX_GRAD_NORM)
        # self.net_scaler.step(self.ptr_optimizer)
        # self.net_scaler.update()

        if torch.isnan(SN_grad_norm).any() or torch.isinf(SN_grad_norm).any():
            with open('NAN.txt', 'a') as f:
                # Flag=0
                # for name,parm in self.ptr_network.named_parameters():
                #     if torch.isnan(parm.grad).any() or torch.isinf(parm.grad).any() or torch.isinf(torch.neg(parm.grad)):
                #         Flag=1
                # if Flag==1:
                print('obs:{}'.format(obs), file=f)
                print('global_state:{}'.format(global_states), file=f)
                print("actions:{}".format(actions), file=f)
                print("conflict_mask:{}".format(conflict_mask), file=f)
                print("discount_rewards:{}".format(discount_rewards), file=f)
                print("move_agent_index:{}".format(move_agent_index), file=f)
                print("prob:{}".format(prob), file=f)
                print("SN_loss:{}".format(SN_loss), file=f)
                print("_________________________________")
                for name, parm in self.ptr_network.named_parameters():
                    print('name:{}, parm:{}, parm.grad:{}'.format(name, parm, parm.grad), file=f)
                print("***********************************", file = f)

        SN_list = [SN_loss.cpu().detach().numpy(), SN_grad_norm.cpu().detach().numpy()]
        return SN_list
