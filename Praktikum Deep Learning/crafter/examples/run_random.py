import argparse
import sys
import crafter
print(crafter.__file__)
import tqdm
import numpy as np
import pygame
from PIL import Image

# Parse Arguments
parser = argparse.ArgumentParser()
parser.add_argument('--outdir', default='logdir/crafter_noreward-random/0')
parser.add_argument('--steps', type=float, default=50)  # 1e6 -> 5 geändert
parser.add_argument('--render', action='store_true', help='Render the environment')
parser.add_argument('--fps', type=int, default=5, help='Frames per second for rendering')
args = parser.parse_args()

# Define Env
env = crafter.Env()
env = crafter.Recorder(
    env, args.outdir,
    save_stats=True,
    save_episode=False,
    save_video=False,
)
action_space = env.action_space

done = True
step = 0
bar = tqdm.tqdm(total=args.steps, smoothing=0)


if args.render:
    pygame.init()
    screen = pygame.display.set_mode((600, 600))  # Window size
    clock = pygame.time.Clock()

while step < args.steps:
    if done:
        env.reset()
        done = False
    _, _, done, _ = env.step(action_space.sample())
    step += 1
    bar.update(1)
    # Rendering
    if args.render:
        image = env.render(size=(600, 600)) 
        surface = pygame.surfarray.make_surface(image.transpose((1, 0, 2)))
        screen.blit(surface, (0, 0))
        pygame.display.flip()
        clock.tick(args.fps)  

if args.render:
    pygame.quit()
env.close()  # Umgebung sauber schließen
