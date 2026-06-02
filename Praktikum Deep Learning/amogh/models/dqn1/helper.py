import gymnasium as gym
import math
import random
import matplotlib
import matplotlib.pyplot as plt
from collections import namedtuple, deque
from itertools import count

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

def run_DQN1(env_name, rounds, learning_rate, mode, model_path):
    # Initialize the gym environment
    env = gym.make(env_name)

    # Set up matplotlib for plotting
    is_ipython = 'inline' in matplotlib.get_backend()
    if is_ipython:
        from IPython import display

    plt.ion()  # Enable interactive mode for dynamic plotting

    # Determine the device (GPU/CPU) to use for computation
    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else
        "cpu"
    )

    # Define a named tuple to store transitions in the replay memory
    Transition = namedtuple('Transition',
                            ('state', 'action', 'next_state', 'reward'))

    # Define a class for the Replay Memory
    class ReplayMemory(object):
        def __init__(self, capacity):
            self.memory = deque([], maxlen=capacity)

        def push(self, *args):
            """Save a transition"""
            self.memory.append(Transition(*args))

        def sample(self, batch_size):
            """Sample a batch of transitions"""
            return random.sample(self.memory, batch_size)

        def __len__(self):
            """Return the current size of internal memory"""
            return len(self.memory)
        
    # Define the Deep Q-Network (DQN) architecture
    class DQN(nn.Module):
        def __init__(self, n_observations, n_actions):
            super(DQN, self).__init__()
            self.layer1 = nn.Linear(n_observations, 128)
            self.layer2 = nn.Linear(128, 128)
            self.layer3 = nn.Linear(128, n_actions)

        def forward(self, x):
            # Forward pass: compute the Q-values for the given state
            x = F.relu(self.layer1(x))
            x = F.relu(self.layer2(x))
            return self.layer3(x)
        
    # Hyperparameters for training
    BATCH_SIZE = 128  # Number of transitions to sample from the replay buffer
    GAMMA = 0.99  # Discount factor for future rewards
    EPS_START = 0.9  # Initial epsilon value for epsilon-greedy policy
    EPS_END = 0.05  # Final epsilon value after decay
    EPS_DECAY = 1000  # Controls the rate of epsilon decay
    TAU = 0.005  # Update rate for the target network
    LR = learning_rate  # Learning rate for the optimizer

    # Initialize the policy and target networks
    n_actions = env.action_space.n
    state, info = env.reset()
    n_observations = len(state)

    policy_net = DQN(n_observations, n_actions).to(device)
    target_net = DQN(n_observations, n_actions).to(device)
    target_net.load_state_dict(policy_net.state_dict())

    # Initialize the optimizer and replay memory
    optimizer = optim.AdamW(policy_net.parameters(), lr=LR, amsgrad=True)
    memory = ReplayMemory(10000)

    # Initialize the step counter for epsilon decay
    steps_done = 0

    # Function to select an action using an epsilon-greedy policy
    def select_action(state):
        nonlocal steps_done  # Reference the outer scope variable
        sample = random.random()
        eps_threshold = EPS_END + (EPS_START - EPS_END) * \
            math.exp(-1. * steps_done / EPS_DECAY)
        steps_done += 1
        if sample > eps_threshold:
            with torch.no_grad():
                # Select action with the highest expected reward
                return policy_net(state).max(1).indices.view(1, 1)
        else:
            # Select a random action
            return torch.tensor([[env.action_space.sample()]], device=device, dtype=torch.long)

    # List to store the duration of each episode
    episode_durations = []

    # Function to plot the durations of episodes
    def plot_durations(show_result=False):
        plt.figure(1)
        durations_t = torch.tensor(episode_durations, dtype=torch.float)
        if show_result:
            plt.title('Result')
        else:
            plt.clf()
            plt.title('Training...')
        plt.xlabel('Episode')
        plt.ylabel('Duration')
        plt.plot(durations_t.numpy())
        # Plot the 100-episode running average
        if len(durations_t) >= 100:
            means = durations_t.unfold(0, 100, 1).mean(1).view(-1)
            means = torch.cat((torch.zeros(99), means))
            plt.plot(means.numpy())

        plt.pause(0.001)  # Pause to update the plot
        if is_ipython:
            if not show_result:
                display.display(plt.gcf())
                display.clear_output(wait=True)
            else:
                display.display(plt.gcf())

        f = open("{}\\logs\\dqn1_training_logs_{}.txt".format(model_path, learning_rate), "a")
        print(
            "episode",
            i_episode,
            "duration %.1f" % (t + 1),
            "total episodes", 
            num_episodes, 
            file=f)
        f.close()


    # Function to optimize the model using the sampled transitions
    def optimize_model():
        if len(memory) < BATCH_SIZE:
            return
        transitions = memory.sample(BATCH_SIZE)
        batch = Transition(*zip(*transitions))

        # Mask for non-final states
        non_final_mask = torch.tensor(tuple(map(lambda s: s is not None,
                                                batch.next_state)), device=device, dtype=torch.bool)
        non_final_next_states = torch.cat([s for s in batch.next_state
                                           if s is not None])
        state_batch = torch.cat(batch.state)
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward)

        # Compute Q(s_t, a) for the current states
        state_action_values = policy_net(state_batch).gather(1, action_batch)

        # Compute V(s_{t+1}) for the next states using the target network
        next_state_values = torch.zeros(BATCH_SIZE, device=device)
        with torch.no_grad():
            next_state_values[non_final_mask] = target_net(non_final_next_states).max(1).values
        
        # Compute the expected Q values
        expected_state_action_values = (next_state_values * GAMMA) + reward_batch

        # Compute the loss using Huber loss (SmoothL1Loss)
        criterion = nn.SmoothL1Loss()
        loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

        # Optimize the model by backpropagating the loss
        optimizer.zero_grad()
        loss.backward()

        # Apply gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_value_(policy_net.parameters(), 100)
        optimizer.step()

    # Determine the number of episodes based on the available hardware
    if torch.cuda.is_available() or torch.backends.mps.is_available():
        num_episodes = rounds
    else:
        num_episodes = 50

    # Main training loop
    for i_episode in range(num_episodes):
        # Reset the environment and get the initial state
        state, info = env.reset()
        state = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        for t in count():
            # Select and perform an action
            action = select_action(state)
            observation, reward, terminated, truncated, _ = env.step(action.item())
            reward = torch.tensor([reward], device=device)
            done = terminated or truncated

            # Move to the next state
            if terminated:
                next_state = None
            else:
                next_state = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)

            # Store the transition in memory
            memory.push(state, action, next_state, reward)

            # Update the current state
            state = next_state

            # Optimize the model
            optimize_model()

            # Perform a soft update of the target network
            target_net_state_dict = target_net.state_dict()
            policy_net_state_dict = policy_net.state_dict()
            for key in policy_net_state_dict:
                target_net_state_dict[key] = policy_net_state_dict[key]*TAU + target_net_state_dict[key]*(1-TAU)
            target_net.load_state_dict(target_net_state_dict)

            # Check if the episode has ended
            if done:
                episode_durations.append(t + 1)
                plot_durations()  # Update the plot with the latest duration
                break

    print('Complete')
    plot_durations(show_result=True)  # Display the final results
    plt.ioff()  # Turn off interactive plotting
    plt.show()  # Show the plot
