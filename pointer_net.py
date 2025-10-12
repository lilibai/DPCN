import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp.autocast_mode import autocast

from alg_parameters import *
from transformer.encoder_model import TransformerEncoder


def normalized_columns_initializer(weights, std=1.0):
    """weight initializer"""
    out = torch.randn(weights.size())
    out *= std / torch.sqrt(out.pow(2).sum(1).expand_as(out))
    return out


def weights_init(m):
    """initialize weights"""
    class_name = m.__class__.__name__
    if class_name.find('Conv') != -1:
        weight_shape = list(m.weight.data.size())
        fan_in = np.prod(weight_shape[1:4])
        fan_out = np.prod(weight_shape[2:4]) * weight_shape[0]
        w_bound = np.sqrt(6. / (fan_in + fan_out))
        m.weight.data.uniform_(-w_bound, w_bound)
        m.bias.data.fill_(0)
    elif class_name.find('Linear') != -1:
        weight_shape = list(m.weight.data.size())
        fan_in = weight_shape[1]
        fan_out = weight_shape[0]
        w_bound = np.sqrt(6. / (fan_in + fan_out))
        m.weight.data.uniform_(-w_bound, w_bound)
        if m.bias is not None:
            m.bias.data.fill_(0)


class PointerNet(nn.Module):
    """network with transformer-based communication mechanism"""

    def __init__(self):
        """initialization"""
        super(PointerNet, self).__init__()
        self.conv1 = nn.Conv2d(NetParameters.NUM_CHANNEL, NetParameters.NET_SIZE // 4, 2, 1, 1)
        self.conv1a = nn.Conv2d(NetParameters.NET_SIZE // 4, NetParameters.NET_SIZE // 4, 2, 1, 1)
        self.conv1b = nn.Conv2d(NetParameters.NET_SIZE // 4, NetParameters.NET_SIZE // 4, 2, 1, 1)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(NetParameters.NET_SIZE // 4, NetParameters.NET_SIZE // 2, 2, 1, 1)
        self.conv2a = nn.Conv2d(NetParameters.NET_SIZE // 2, NetParameters.NET_SIZE // 2, 2, 1, 1)
        self.conv2b = nn.Conv2d(NetParameters.NET_SIZE // 2, NetParameters.NET_SIZE // 2, 2, 1, 1)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(NetParameters.NET_SIZE // 2, 224, 3, 1, 0)
        self.Embedding = nn.Embedding(5, 32)

        self.norm = nn.LayerNorm(256, 1e-6)
        self.dropout = nn.Dropout(0.1)
        self.norm2 = nn.LayerNorm(256, 1e-6)
        self.dropout2 = nn.Dropout(0.1)
        self.QL = nn.Linear(256, 256, False)
        self.KL = nn.Linear(256, 256, False)
        self.VL = nn.Linear(256, 256, False)
        self.QL2 = nn.Linear(256, 256, False)
        self.KL2 = nn.Linear(256, 256, False)
        self.VL2 = nn.Linear(256, 256, False)

        self.att_dim = 256
        self.self_attention = nn.MultiheadAttention(256, 1, batch_first=True)
        self.attention = nn.MultiheadAttention(self.att_dim, 1, batch_first=True)

        self.fc1 = nn.Linear(256, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(512, 256)
        self.fc4 = nn.Linear(256, 256)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)

    # @autocast()
    def forward(self, obs, global_state, action, mask):
        """run neural network"""
        obs = obs.to(torch.float32)
        action = action.view(-1, 5, 1)
        batch_size = action.shape[0]
        num_agent = action.shape[1]
        mask = mask.view(batch_size, num_agent)

        obs = torch.reshape(obs, (-1, NetParameters.NUM_CHANNEL, EnvParameters.FOV_SIZE, EnvParameters.FOV_SIZE))
        # matrix input
        x_1 = F.relu(self.conv1(obs))
        x_1 = F.relu(self.conv1a(x_1))
        x_1 = F.relu(self.conv1b(x_1))
        x_1 = self.pool1(x_1)
        x_1 = F.relu(self.conv2(x_1))
        x_1 = F.relu(self.conv2a(x_1))
        x_1 = F.relu(self.conv2b(x_1))
        x_1 = self.pool2(x_1)
        x_1 = self.conv3(x_1)
        x_1 = F.relu(x_1.view(x_1.size(0), -1))  # batch_size * 5 * 512

        action = action.view(batch_size * num_agent, -1).to(torch.int32)
        x_2 = self.Embedding(action).view(batch_size * num_agent, -1)

        x_3 = torch.cat([x_1, x_2], 1)
        x_3 = x_3.view(batch_size, num_agent, -1)  # batch, num_agent, 256
        Q = self.QL(x_3)
        K = self.KL(x_3)
        V = self.VL(x_3)
        x, _ = self.self_attention(Q, K, V, key_padding_mask=mask)
        x, _ = self.self_attention(x_3, x_3, x_3, key_padding_mask=mask)
        x = x_3 + self.dropout(x)
        x = self.norm(x)  # 256

        x_4 = F.relu(self.fc1(x))  # 256
        x_4 = F.relu(self.fc2(x_4))  # 256
        x = self.norm2(x + self.dropout2(x_4))  # 256

        global_state = global_state.view(batch_size, -1, 512).to(torch.float32)  # 512
        y = F.relu(self.fc3(global_state))  # 256
        y = self.fc4(y)
        y = self.avg_pool(y.transpose(1, 2))
        y = y.transpose(1, 2)
        Q2 = self.QL2(y)
        K2 = self.KL2(x)
        V2 = self.VL2(x)
        output, weight = self.attention(Q2, K2, V2, key_padding_mask=mask)

        return weight
