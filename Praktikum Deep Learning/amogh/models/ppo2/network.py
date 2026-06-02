"""
    This file defines a neural network module for use as actor and critic networks in PPO.
"""

import torch
from torch import nn
import torch.nn.functional as F
import numpy as np

class FeedForwardNN(nn.Module):
    """
    A Feed-Forward Neural Network with a fixed architecture:
    - Input dimension -> 64 neurons
    - 64 neurons -> 64 neurons
    - 64 neurons -> Output dimension

    This network can be used for both the actor and critic in PPO.

    Attributes:
        layer1 (nn.Linear): The first fully connected layer.
        layer2 (nn.Linear): The second fully connected layer.
        layer3 (nn.Linear): The output fully connected layer.
    """

    def __init__(self, in_dim, out_dim):
        """
        Initialize the FeedForwardNN with the given input and output dimensions.

        Args:
            in_dim (int): The number of input dimensions.
            out_dim (int): The number of output dimensions.
        """
        super(FeedForwardNN, self).__init__()

        # Define the layers
        self.layer1 = nn.Linear(in_dim, 64)
        self.layer2 = nn.Linear(64, 64)
        self.layer3 = nn.Linear(64, out_dim)

    def forward(self, obs):
        """
        Perform a forward pass through the network.

        Args:
            obs (torch.Tensor or np.ndarray): The input observation. If a numpy array is provided, it will be converted to a tensor.

        Returns:
            torch.Tensor: The output of the network after applying the layers and activation functions.
        """
        # Convert observation to tensor if it's a numpy array
        if isinstance(obs, np.ndarray):
            obs = torch.tensor(obs, dtype=torch.float)

        # Forward pass through the network
        activation1 = F.relu(self.layer1(obs))
        activation2 = F.relu(self.layer2(activation1))
        output = self.layer3(activation2)

        return output
