import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class Net(nn.Module):
    def __init__(self, input_dim=18, output_dim=5):
        """Fallback basic network"""
        super(Net, self).__init__()
        hidden_size = 64
        self.fc1 = nn.Linear(input_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

class NoisyLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, sigma_init: float = 0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.mu_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.sigma_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.mu_bias = nn.Parameter(torch.empty(out_features))
        self.sigma_bias = nn.Parameter(torch.empty(out_features))

        self.register_buffer("eps_weight", torch.zeros(out_features, in_features))
        self.register_buffer("eps_bias", torch.zeros(out_features))

        self._sigma_init = sigma_init
        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self):
        bound = 1.0 / math.sqrt(self.in_features)
        self.mu_weight.data.uniform_(-bound, bound)
        self.mu_bias.data.uniform_(-bound, bound)
        self.sigma_weight.data.fill_(self._sigma_init / math.sqrt(self.in_features))
        self.sigma_bias.data.fill_(self._sigma_init / math.sqrt(self.in_features))

    @staticmethod
    def _factorized_noise(size: int) -> torch.Tensor:
        x = torch.randn(size)
        return x.sign() * x.abs().sqrt()

    def reset_noise(self):
        eps_in = self._factorized_noise(self.in_features)
        eps_out = self._factorized_noise(self.out_features)
        self.eps_weight.copy_(eps_out.outer(eps_in))
        self.eps_bias.copy_(eps_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            weight = self.mu_weight + self.sigma_weight * self.eps_weight
            bias = self.mu_bias + self.sigma_bias * self.eps_bias
        else:
            weight = self.mu_weight
            bias = self.mu_bias
        return F.linear(x, weight, bias)


class DuelingQNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int = 108,         
        output_dim: int = 5,
        hidden_dims: tuple = (256, 128),
        obs_dim: int = 18,          
        lstm_hidden: int = 128,
        attn_heads: int = 4
    ):
        super().__init__()
        
        self.obs_dim = obs_dim
        self.n_frames = input_dim // obs_dim 

        self.feature_extractor = nn.Sequential(
            nn.Linear(self.obs_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, lstm_hidden),
            nn.LayerNorm(lstm_hidden),
            nn.ReLU()
        )

        self.lstm = nn.LSTM(
            input_size=lstm_hidden, 
            hidden_size=lstm_hidden, 
            num_layers=1, 
            batch_first=True
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=lstm_hidden, 
            num_heads=attn_heads, 
            batch_first=True
        )
        self.attn_norm = nn.LayerNorm(lstm_hidden)


        flat_size = self.n_frames * lstm_hidden

        self.value_stream = nn.Sequential(
            nn.Linear(flat_size, hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], 1),
        )
        
        self.advantage_stream = nn.Sequential(
            nn.Linear(flat_size, hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], output_dim),
        )

    def forward(self, x):
        B = x.size(0)

        x_frames = x.view(B, self.n_frames, self.obs_dim)

        x_flat = x_frames.view(B * self.n_frames, self.obs_dim)
        features = self.feature_extractor(x_flat)

        features = features.view(B, self.n_frames, -1)

        lstm_out, _ = self.lstm(features)

        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        
        attn_out = self.attn_norm(lstm_out + attn_out)

        attn_flat = attn_out.contiguous().view(B, -1)

        value = self.value_stream(attn_flat)
        advantage = self.advantage_stream(attn_flat)

        return value + (advantage - advantage.mean(dim=1, keepdim=True))

    def reset_noise(self):
        pass

def createValueNetwork(input_dim, output_dim):
    return Net(input_dim, output_dim)