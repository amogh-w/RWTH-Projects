import argparse
import crafter
import stable_baselines3
from stable_baselines3 import DQN
from stable_baselines3 import A2C
from stable_baselines3 import PPO
import pygame
import tqdm
from sb3_contrib import RecurrentPPO 

# Parse Arguments
parser = argparse.ArgumentParser()
parser.add_argument('--model_path', default='ppo_crafter_model')
parser.add_argument('--steps', type=float, default=100)  # 50 Steps
parser.add_argument('--render', action='store_true', help='Render the environment')
parser.add_argument('--fps', type=int, default=5, help='Frames per second for rendering')
args = parser.parse_args()

#Creating Envirionment
env = crafter.Env()
env.seed(0) # Non Random
env = crafter.Recorder(
    env, 'logdir/crafter_reward-ppo/0',
    save_stats=False,
    save_episode=False,
    save_video=False,
)

################### Loading #######################################
#model = DQN.load("DQN_policy", env)
#model = PPO.load("PPO_explor_0.0003_gamma_0.99", env)
model = RecurrentPPO.load("RecurrentPPO")
done = True
step = 0
bar = tqdm.tqdm(total=args.steps, smoothing=0)


################################ For Rendering and Running RL Live #############################
if args.render:
    pygame.init()
    screen = pygame.display.set_mode((600, 600))  
    clock = pygame.time.Clock()

while step < args.steps:
    if done:
        obs = env.reset()
        done = False
    action, _states = model.predict(obs, deterministic=False)
    obs, _, done, info = env.step(action)
    step += 1
    bar.update(1)
    
    if args.render:
        image = env.render(size=(600, 600)) 
        surface = pygame.surfarray.make_surface(image.transpose((1, 0, 2)))
        screen.blit(surface, (0, 0))
        pygame.display.flip()
        clock.tick(args.fps)

if args.render:
    pygame.quit()
env.close()
