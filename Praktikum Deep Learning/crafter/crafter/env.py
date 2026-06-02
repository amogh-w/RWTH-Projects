import collections

import numpy as np
import torch
from . import constants
from . import engine
from . import objects
from . import worldgen
from scipy.ndimage import convolve

from gym.spaces import Box # Added for observation_space

from collections import deque
from gym import spaces
import gym

# Gym is an optional dependency.
try:
  import gym
  DiscreteSpace = gym.spaces.Discrete
  BoxSpace = gym.spaces.Box
  DictSpace = gym.spaces.Dict
  BaseClass = gym.Env
except ImportError:
  DiscreteSpace = collections.namedtuple('DiscreteSpace', 'n')
  BoxSpace = collections.namedtuple('BoxSpace', 'low, high, shape, dtype')
  DictSpace = collections.namedtuple('DictSpace', 'spaces')
  BaseClass = object


class Env(BaseClass):

  def __init__(
      self, area=(64, 64), view=(9, 9), size=(64, 64), #area 64 -> 8
      reward=True, length=10000, seed=None):
    view = np.array(view if hasattr(view, '__len__') else (view, view))
    size = np.array(size if hasattr(size, '__len__') else (size, size))
    seed = np.random.randint(0, 2**31 - 1) if seed is None else seed
    self._area = area
    self._view = view
    self._size = size
    self._reward = reward
    self._length = length
    self._seed = seed
    self._episode = 0
    self._world = engine.World(area, constants.materials, (12, 12))
    self._textures = engine.Textures(constants.root / 'assets')
    item_rows = int(np.ceil(len(constants.items) / view[0]))
    self._local_view = engine.LocalView(
        self._world, self._textures, [view[0], view[1] - item_rows])
    self._item_view = engine.ItemView(
        self._textures, [view[0], item_rows])
    self._sem_view = engine.SemanticView(self._world, [
        objects.Player, objects.Cow, objects.Zombie,
        objects.Skeleton, objects.Arrow, objects.Plant])
    self._step = None
    self._player = None
    self._last_health = None
    self._unlocked = None
    # Some libraries expect these attributes to be set.
    self.reward_range = None
    self.metadata = {'render_modes': ['human', 'rgb_array']} ################################### None
    ###################################### Added ########################################
    # Getting segmentation of player position in array of tokens or number: 
    # I dont know the difference between local semantic view and embeddingview, both in engine.py
    self._local_token_view = engine.LocalSemanticView(self._world, [objects.Player, objects.Cow, objects.Zombie, objects.Skeleton, objects.Arrow, objects.Plant],
                                                       [view[0], view[1] - item_rows])
    self._embedding_local_token_view = engine.EmbeddingView(
            self._world, 
            [objects.Player, objects.Cow, objects.Zombie, objects.Skeleton, objects.Arrow, objects.Plant], 
            [view[0], view[1] - item_rows]
        )
    self.visit_counts = np.zeros((64, 64)) # For counting how often we visit certain position
    ########################################### CHANGING STATE AS INPUT FOR REINFORCMENT LEARNING ###########
#   @property
#   def observation_space(self):
#     return BoxSpace(0, 255, tuple(self._size) + (3,), np.uint8)
# FOR LLM ####################################
#   @property
#   def observation_space(self):
#     low = np.array([-1]*10)  
#     high = np.array([9]*10)
#     return  Box(low=np.full((10, 7), -np.inf, dtype=np.float32), 
#                         high=np.full((10, 7), np.inf, dtype=np.float32), 
#                         dtype=np.float32)

# ADDED ############################################
    history_length = 20
    self.history_length = history_length  # Number of previous actions we want to consider
    self.num_actions = 6
        
    num_features = 257  # Total number of features in a flattened state
    total_features = num_features + (history_length * self.num_actions) + (history_length * 3)  # add reaq features
        
#    self.observation_space = spaces.Box(low=0, high=1, shape=(total_features,), dtype=np.float32)
        
        # Initialize action history with zero-vectors
    self.action_history = deque([np.zeros(self.num_actions) for _ in range(history_length)], maxlen=history_length)
   # Initialize reaq history with zero-vectors
    self.reaq_history = deque([np.zeros(3) for _ in range(history_length)], maxlen=history_length)
        
  
# FOR RL   ######################################
  @property
  def observation_space(self):
#     num_planes = 3
#     height = 10
#     width = 7
#     low = np.zeros((num_planes, height, width), dtype=np.float32)  # All elements initialized to 0
#     high = np.ones((num_planes, height, width), dtype=np.float32)  # All elements initialized to 1
#     return Box(low=low, high=high, dtype=np.float32)
 
    # With Zombies:
    history_length = 20
    num_features = 257 # 210 from the grid and 5 from the player attributes
    total_features = num_features + (history_length * self.num_actions) + (history_length * 3)
    # Without Zombies
#    num_features = 194
    
    low = np.zeros(num_features, dtype=np.float32)  # All elements initialized to 0
    high = np.ones(num_features, dtype=np.float32)  # All elements initialized to 1
 #   return spaces.Box(low=low, high=high, dtype=np.float32)
    return spaces.Box(low=0, high=1, shape=(total_features,), dtype=np.float32) # Added
###########################################################################################################
  @property
  def action_space(self):
    return DiscreteSpace(len(constants.actions))

  @property
  def action_names(self):
    return constants.actions
# For adding that we visited state
  def visit_reward(self, x, y):
    self.visit_counts[x, y] += 1
    return 0.05 / np.sqrt(self.visit_counts[x, y])
  
  def reset(self, create_map=False):
    center = (self._world.area[0] // 2, self._world.area[1] // 2)
    self._episode += 1
    self._step = 0
    self._world.reset(seed=hash((self._seed, self._episode)) % (2 ** 31 - 1))
    self._update_time()
    self._player = objects.Player(self._world, center)
    self._last_health = self._player.health
    self._world.add(self._player)
    self._unlocked = set()
    worldgen.generate_world(self._world, self._player)
    
    # BK: The altered observation seems to use different dimensions and causes a ValueError
    if create_map:
       return self.render()
    
    # ADDED #
    self.action_history.clear()
    self.reaq_history.clear()
    self.action_history.extend([np.zeros(self.num_actions) for _ in range(self.history_length)])
    
    ############### Adding drink/eat/kill info 
    self.reaq_history.extend([np.zeros(3) for _ in range(self.history_length)])
        
    initial_state = self._obs().flatten()
    state_with_histories = np.concatenate([
            initial_state,
            np.concatenate([action for action in self.action_history]),
            np.concatenate([reaq for reaq in self.reaq_history])
        ])
        
    return state_with_histories, self._create_info_dict()
  
  def _create_info_dict(self) -> dict[str, ...]:
    return {
        'inventory': self._player.inventory.copy(),
        'achievements': self._player.achievements.copy(),
        # 'discount': 1 - float(dead),
        # 'semantic': self._sem_view(),
       'player_pos': self._player.pos,
        #Added Cow position ##############################################################################
        'cow_pos': [obj.pos for obj in self._world.objects if isinstance(obj, objects.Cow) and np.abs(self._player.pos[0] - obj.pos[0]) < self._view[0]/2 and np.abs(self._player.pos[1] - obj.pos[1]) < (self._view[1]-2)/2], 
        #  'reward': reward,
        # Added water position ###############################
        'water_pos': [pos for pos in self._world.water_positions
    if np.abs(self._player.pos[0] - pos[0]) < self._view[0]/2 
    and np.abs(self._player.pos[1] - pos[1]) < (self._view[1]-2)/2],
        #added food,water,energy level ###################################################################
        'food': self._player.food,
        'water': self._player.water,
        'energy': self._player.energy,
     #   added informationen if the player sleeping True/False
       'sleeping': self._player.sleeping,
        #added semantic local view of player
#         'semantic_local': token_view,
# #        'dead_info': dead_info,
# #         'locations': self.visit_counts,
# #         'water_pos': self._world.water_positions
#         'reac': reac
    }

  def step(self, action):
    # Getting food, water, energy level
    previous_food = self._player.food
    previous_water = self._player.water
    previous_energy = self._player.energy
    self._step += 1
    self._update_time()
    self._player.action = constants.actions[action]
    for obj in self._world.objects:
      if self._player.distance(obj) < 2 * max(self._view):
        obj.update()
    if self._step % 10 == 0:
      for chunk, objs in self._world.chunks.items():
        # xmin, xmax, ymin, ymax = chunk
        # center = (xmax - xmin) // 2, (ymax - ymin) // 2
        # if self._player.distance(center) < 4 * max(self._view):
        self._balance_chunk(chunk, objs)
    obs = self._obs()
    reward = (self._player.health - self._last_health) / 10
    # Getting negative reward if we decrease else positive if we increase for level <=threshold:
    threshold = -1
    if previous_food <= threshold:
        if self._player.food <= previous_food:
            reward += (self._player.food - previous_food) / 10
        else: 
            reward += (min(self._player.food,threshold) - previous_food) / 10
    if previous_water <= threshold:
        if self._player.water <= previous_water:
            reward += (self._player.water - previous_water) / 10
        else: 
            reward += (min(self._player.water,threshold) - previous_water) / 10 
    if previous_energy <= threshold:
        if self._player.energy <= previous_energy:
            reward += (self._player.energy - previous_energy) / 10
        else: 
            reward += (min(self._player.energy,threshold) - previous_energy) / 10
    # For Exploration
#    player_pos = self._player.pos 
#    reward += self.visit_reward(player_pos[0], player_pos[1]) # Exploration reward
    ############################### REWARD #################################################################
    ######################### Reward for increasing food, water, energy ###################################
#     if previous_food < self._player.food:
#         reward += 0.1  # Add reward for eating when food is less than 9
#     if previous_water < self._player.water:
#         reward += 0.01
#     if self._player.sleeping:
#         reward += 0.002
    ###########################################################################################
    # Check if the Agent ate or drink
    reac = 0
    if previous_food < self._player.food:
        reac = 1
    if previous_water < self._player.water:
        reac = 2
    self._last_health = self._player.health
    unlocked = {
        name for name, count in self._player.achievements.items()
        if count > 0 and name not in self._unlocked}
    if unlocked:
      self._unlocked |= unlocked
      reward += 1 
    dead = self._player.health <= 0
    over = self._length and self._step >= self._length
    done = dead or over
    #ADDED START
    ##############################################################
    token_view = self._local_token_view.local_token_view(self._player) # Getting local view in token
    ##############################################################
    # ADDED ENDING
#    dead_info = []
    # For Heapmap ##################################
    player_pos = self._player.pos
    # self.visit_counts[player_pos[0], player_pos[1]] += 1 # ≙ (y, x)
    self.visit_counts[player_pos[1], player_pos[0]] += 1 # ≙ (x, y)
    
    dead_info = {}
    if dead == True:
        # dead_info = [self._player.food, self._player.water, self._player.energy]
        dead_info = {
           'food': self._player.food,
           'water': self._player.water,
           'energy': self._player.energy
        }
    info = {
        'inventory': self._player.inventory.copy(),
        'achievements': self._player.achievements.copy(),
        'discount': 1 - float(dead),
        'semantic': self._sem_view(),
       'player_pos': self._player.pos,
        #Added Cow position ##############################################################################
        'cow_pos': [obj.pos for obj in self._world.objects if isinstance(obj, objects.Cow) and np.abs(self._player.pos[0] - obj.pos[0]) < self._view[0]/2 and np.abs(self._player.pos[1] - obj.pos[1]) < (self._view[1]-2)/2], 
         'reward': reward,
        # Added water position ###############################
        'water_pos': [pos for pos in self._world.water_positions
    if np.abs(self._player.pos[0] - pos[0]) < self._view[0]/2 
    and np.abs(self._player.pos[1] - pos[1]) < (self._view[1]-2)/2],
        #added food,water,energy level ###################################################################
        'food': self._player.food,
        'water': self._player.water,
        'energy': self._player.energy,
     #   added informationen if the player sleeping True/False
       'sleeping': self._player.sleeping,
        #added semantic local view of player
        'semantic_local': token_view,
        'dead_info': dead_info,
        'locations': self.visit_counts,
#         'water_pos': self._world.water_positions
        'reac': reac
    }
    if not self._reward:
      reward = 0.0
 #   print(reward)
    # ADDED 
    next_state_flat = obs.flatten()

   # action one-hot encoded
    action_one_hot = np.zeros(self.num_actions)
    action_one_hot[action] = 1
    self.action_history.append(action_one_hot)


        # process info['reaq'] and convert to one-hot
    reaq_value = info.get('reaq', 0)
    reaq_one_hot = np.zeros(3)
    reaq_one_hot[reaq_value] = 1
    self.reaq_history.append(reaq_one_hot)

        # Concatenate state with action and reaq histories
    state_with_histories = np.concatenate([
            next_state_flat,
            np.concatenate([action for action in self.action_history]), 
            np.concatenate([reaq for reaq in self.reaq_history])
        ])
    return state_with_histories, reward, done, info

  def render(self, size=None):
    size = size or self._size
    unit = size // self._view
    canvas = np.zeros(tuple(size) + (3,), np.uint8)
    local_view = self._local_view(self._player, unit)
    item_view = self._item_view(self._player.inventory, unit)
    view = np.concatenate([local_view, item_view], 1)
    border = (size - (size // self._view) * self._view) // 2
    (x, y), (w, h) = border, view.shape[:2]
    canvas[x: x + w, y: y + h] = view
    return canvas.transpose((1, 0, 2))

    if mode == 'rgb_array':
        return canvas.transpose((1, 0, 2))  # gym's rgb_array mode expects HWC format
    elif mode == 'human':
        if not hasattr(self, '_window'):
            import pygame
            pygame.init()
            self._window = pygame.display.set_mode(tuple(size))
        pygame.surfarray.blit_array(self._window, canvas.transpose((1, 0, 2)))
        pygame.display.flip()
        return None
    else:
        raise NotImplementedError(f"Render mode {mode} is not implemented.")

################################ BEFORE '''''''''''''''''''''''''''''''
#   def _obs(self):
#     return self.render()

####################### Changed observations State######################################################
  def _obs(self):
#############################################################################################    
    # Cow position
#     cow_pos = [obj.pos for obj in self._world.objects if isinstance(obj, objects.Cow) 
#                and np.abs(self._player.pos[0] - obj.pos[0]) < self._view[0]/2 and np.abs(self._player.pos[1] - obj.pos[1]) < (self._view[1]-2)/2
#               ]
#     cow_pos = min(cow_pos, key=lambda pos: abs(player_pos[0] - pos[0]) + abs(player_pos[1] - pos[1]))  if cow_pos else [-1, -1]
#     cow_pos = [min(cow_pos, key=lambda pos: abs(player_pos[0] - pos[0]) + abs(player_pos[1] - pos[1]))[0] - player_pos[0], 
#            min(cow_pos, key=lambda pos: abs(player_pos[0] - pos[0]) + abs(player_pos[1] - pos[1]))[1] - player_pos[1]] if cow_pos else [0, 0]

    
    # nearest water position
#     water_pos = [pos for pos in self._world.water_positions
#     if np.abs(self._player.pos[0] - pos[0]) < self._view[0]/2 
#     and np.abs(self._player.pos[1] - pos[1]) < (self._view[1]-2)/2]
#     water_pos = min(water_pos, key=lambda pos: abs(player_pos[0] - pos[0]) + abs(player_pos[1] - pos[1])) if water_pos else [-1, -1]
    
    # Levels
    food = self._player.food
    water = self._player.water
    energy = self._player.energy
    sleeping = self._player.sleeping
    
#     state = np.array([
#  #       player_pos[0], player_pos[1],
#         cow_pos[0], cow_pos[1],
#      #   water_pos[0], water_pos[1],
#         food#, water#, energy, sleeping
#     ])

   
    state = self._local_token_view.local_view(self._player.pos)
  #  print(state)
    ###################### FOR LLM ######################
#     #for food, water, energy tracking 
#     additional_row = np.array([self._player.health, food, water, energy, 0, 0, 0])
#     #adding to state informations
#     state = np.vstack((state, additional_row))
    ##################### END ##################################
    ############################ RL ##############################################
    
    # WITH ZOMBIES
    #### Creating Channels because of Categorical Data ############ RL else does not learn
    categories = [3, 0, 14, 15] # 1 -> grass, 2 -> sand, 3-> water, 14 -> cow, 15 -> Zombies 0 -> Boundaries always changes carefull!!!!
    # WITHOUT ZOMBIES
#    categories = [3, 14, 0]
    # Generate binary planes
    binary_planes = [(state == category).astype(int) for category in categories]
    
  #  player_attributes = [self._player.health / 10, food/10, water/10, energy/10, sleeping]
    
    # Single 3D array
    stacked_planes = np.stack(binary_planes, axis=0)
    # For extracting boundaries of water
    kernel = np.array([[0, -1, 0],[-1, 4, -1],[0, -1, 0]])
    # Apply kernel only to the first channel for water
    convolved_first_channel = convolve(stacked_planes[0, :, :], kernel, mode='reflect')
    stacked_planes[0, :, :] = (convolved_first_channel > 0).astype(int)
    
    # FOR MATRIX REPRESENTATION:
#     # For tracking level ect. + normalization
#     additional_row = np.array([[self._player.health, food, water, energy, sleeping*10, 0, 0]]) / 10
#     zero_row = np.zeros_like(additional_row)
#     # Zero row for first two channels, else additional row for the last channel
#     expanded_rows = np.tile(zero_row, (stacked_planes.shape[0], 1, 1))
#     expanded_rows[-1] = additional_row
#     state = np.concatenate((stacked_planes, expanded_rows), axis=1)
    state = stacked_planes
    
    # To extract direction information and if we can eat/drink
    x, y = 4, 3  # Player pos, in the matrix
    # Directions 
    directions = {
        (-1, 0): (x-1, y),  # Left
        (1, 0): (x+1, y),   # Right
        (0, -1): (x, y-1),  # Up
        (0, 1): (x, y+1)    # Down
     }
#    state[0:2, x, y] = -2
    # Check for cow and water channel
    for channel in range(3): #All channels
         if self._player.facing in directions:
             dx, dy = directions[self._player.facing]
             if state[channel, dx, dy] == 1:
                 state[channel, x, y] = 1
    ################################################# END #####################
    #for food tracking 
#     additional_row = np.array([self._player.health+1, food+1, water+1, energy+1, sleeping+1, 1, 1])
#     #adding to state informations
#     state = np.vstack((state, additional_row))
#     state = self._local_token_view.local_view(self._player.pos)
#     additional_row = torch.tensor([self._player.health, food, water, energy, 0, 0, 0], dtype=torch.float32)

#     # Check dimensions and types
#     if isinstance(state, np.ndarray):
#         state = torch.from_numpy(state).float()
    
#     # Stacking additional info
#     state = torch.vstack([state, additional_row.unsqueeze(0)])  # Ensure additional_row is 2D

#     # Adding batch dimension for CNN input compatibility
#     state = state.unsqueeze(0)  # Adding a batch dimension
    #Normalisation
 #   state = (state - 1) / 13
 #   print(state)
    # Player attributes normalized
    player_attributes = np.array([self._player.health/10, food/10, water/10, energy/10, sleeping])
    # Flattening the state matrix from 3D to 1D
    state_flattened = state.reshape(-1)
    # Appending player attributes to the flattened state
    state = np.concatenate([state_flattened, player_attributes])
    
    return state



  def _update_time(self):
    # https://www.desmos.com/calculator/grfbc6rs3h
    progress = (self._step / 300) % 1 + 0.3
    daylight = 1 - np.abs(np.cos(np.pi * progress)) ** 3
    self._world.daylight = daylight

  def _balance_chunk(self, chunk, objs):
    light = self._world.daylight
    self._balance_object(
        chunk, objs, objects.Zombie, 'grass', 6, 0, 0.3, 0.4,
        lambda pos: objects.Zombie(self._world, pos, self._player),
        #no zombie ########################################################################################
        lambda num, space: (0, 3.5 - 3 * light))
    #    (0 if space < 50 else 3.5 - 3 * light, 3.5 - 3 * light))
    self._balance_object(
        chunk, objs, objects.Skeleton, 'path', 7, 7, 0.1, 0.1, 
        lambda pos: objects.Skeleton(self._world, pos, self._player),
        #no skelete ##########################################################################################
        lambda num, space: (0, 2))# (0 if space < 6 else 1, 2))
   #randomly cow spamming
    self._balance_object(
#        chunk, objs, objects.Cow, 'grass', 1, 1 , 1, 0, # 5, 5 -> 1, 1 0.01 -> 1 for prob of spawn cow. 0.1 -> 0 now cow dispanm
        chunk, objs, objects.Cow, 'grass', 5, 5, 0.01, 0, # 0.1 -> 0 cow does not dispawn
        lambda pos: objects.Cow(self._world, pos),  
        #atleast 1 cow #####################################################################################
        lambda num, space: (6, 6))
  #      lambda num, space: (0 if space < 30 else 1, 1.5 + light))


  def _balance_object(
      self, chunk, objs, cls, material, span_dist, despan_dist,
      spawn_prob, despawn_prob, ctor, target_fn):
    xmin, xmax, ymin, ymax = chunk
    random = self._world.random
    creatures = [obj for obj in objs if isinstance(obj, cls)]
    mask = self._world.mask(*chunk, material)
    target_min, target_max = target_fn(len(creatures), mask.sum())
    if len(creatures) < int(target_min) and random.uniform() < spawn_prob:
      xs = np.tile(np.arange(xmin, xmax)[:, None], [1, ymax - ymin])
      ys = np.tile(np.arange(ymin, ymax)[None, :], [xmax - xmin, 1])
      xs, ys = xs[mask], ys[mask]
      if len(xs) > 0: 
         i = random.randint(0, len(xs))
         pos = np.array((xs[i], ys[i])) #for spamming at beginning
         empty = self._world[pos][1] is None
         away = self._player.distance(pos) >= span_dist
         if empty and away:
            self._world.add(ctor(pos))
    elif len(creatures) > int(target_max) and random.uniform() < despawn_prob:
      obj = creatures[random.randint(0, len(creatures))]
      away = self._player.distance(obj.pos) >= despan_dist
      if away:
        self._world.remove(obj)
