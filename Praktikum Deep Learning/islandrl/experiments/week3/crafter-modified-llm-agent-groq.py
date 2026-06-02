import argparse
import crafter
import tqdm
import numpy as np
import pygame
from PIL import Image

import os
from groq import Groq
import json

################### Getting API Key from groq cloud to run LLAMA 3 70B Model fast ############################
client = Groq(
    api_key=os.environ.get("GROQ_API_KEY"),
)


############################## For extracting JSON File in LLM Responde #####################################
def extract_json(response_text):
    try:
        start = response_text.index("{")
        end = response_text.rindex("}") + 1
        json_str = response_text[start:end]
        json.loads(json_str)
        return json_str
    except ValueError as e:
        print("Error extracting JSON:", e)
        return "{}"  # Return an empty JSON object if braces are not found
    except json.JSONDecodeError as e:
        print("Wrong JSON format:", e)
        return '{"error": "Wrong JSON format"}'  # Return a JSON object indicating the error


###################### Memory for LLM #########################################################
def keep_last_three_messages(messages, role):
    # Filtere Messages to only get the last ones
    filtered_messages = [msg for msg in messages if msg["role"] == role][-1:]
    return filtered_messages


######################### getting action given the content #####################################
def get_action(messages):
    output = client.chat.completions.create(
        model="llama3-70b-8192",
        # model = "llama3-8b-8192",
        messages=messages,
        max_tokens=150,  # Adjusted to allow the model to generate a complete response
    )
    print(output.choices[0].message.content)
    json_part = extract_json(output.choices[0].message.content)
    response_json = json.loads(json_part)  # Parse the JSON part of the response

    ############# Need to correct later ##################################
    actions = response_json.get("action", [{}])
    if len(actions) <= 1:
        action_type = actions[0].get("type", "")
    else:
        action_type = actions[1].get("type", "")
    #######################################################################

    # Define the action mapping based on the type
    action_mappings = {"move": {"left": 1, "right": 2, "up": 4, "down": 3}, "eat": 5}
    print(action_type)
    if action_type == "eat":
        return output.choices[0].message.content, action_mappings[action_type]
    elif action_type == "move":
        move_direction = response_json.get("action", [{}])[0].get("direction", "")
        return output.choices[0].message.content, action_mappings["move"].get(
            move_direction, 0
        )

    return (
        output.choices[0].message.content,
        0,
    )  # Default to 0 if no valid action is found


parser = argparse.ArgumentParser()
parser.add_argument("--outdir", default="logdir/crafter_noreward-random/0")
parser.add_argument("--steps", type=float, default=5)  # 1e6 -> 5 geändert
parser.add_argument("--render", action="store_true", help="Render the environment")
parser.add_argument(
    "--fps", type=int, default=5, help="Frames per second for rendering"
)
args = parser.parse_args()

# Creatin Environment
env = crafter.Env()
env = crafter.Recorder(
    env,
    args.outdir,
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
    screen = pygame.display.set_mode((600, 600))
    clock = pygame.time.Clock()

# Message for the LLM, explaining game rul
system_messages = [
    {
        "role": "system",
        "content": """You are in a game and want to survive as long as possible. You can only die if you hunger, food value of 9 means you're full, 0 means you are starving. If you are not hungry, do whatever you want. You can eat the food if you are at pos [x,y] and the food at [x+1,y] or [x-1,y] or [x,y-1] or [x,y+1]. You must supply your responses in the form of valid JSON objects. Your responses will specify which of the following actions you intend to take:
    * Move (direction: "up", "down", "left", "right") [x,y] x for right/left, y for up/down
    * Eat (if you are one position next to the food)
    Here is an example of a valid response:
    {
      "action": [
        {{
          "type": "move",
          "direction": "right"
        }},
        {{
          "type": "eat"
        }}
      ]
    }.""",
    }
]
messages = system_messages

while step < args.steps:
    # Skipping first step
    if step == 0:
        cow_pos = []
        player_pos = []
        hunger = 1

    if done:
        env.reset()
        done = False

    # giving player position and cow position to the LLM. Say food instead of cow.
    if cow_pos:
        description = f"You are on position {player_pos}. Food is on position {cow_pos[0].tolist()}. Your food status is {hunger} out of 9."
    else:
        description = f"You are on position {player_pos}. No food detected. Your food status is {hunger} out of 9. 9 means you're full, 0 means you are starving."

    # Keep last content
    user_messages = keep_last_three_messages(messages, "user")
    assistant_messages = keep_last_three_messages(messages, "assistant")
    messages = user_messages + assistant_messages + system_messages

    messages.append({"role": "user", "content": description})
    output, action = get_action(messages)
    messages.append({"role": "assistant", "content": output})
    print(description)
    print(action)
    print(output)
    _, _, done, info = env.step(action)
    cow_pos = info["cow_pos"]
    player_pos = info["player_pos"]
    hunger = info["hunger"]
    step += 1
    print("Cow position", cow_pos)
    print("Player position", player_pos)
    print("Hunger", hunger)
    bar.update(1)

    if args.render:
        image = env.render(size=(600, 600))  # Rendern der Umgebung in hoher Auflösung
        surface = pygame.surfarray.make_surface(image.transpose((1, 0, 2)))
        screen.blit(surface, (0, 0))
        pygame.display.flip()
        clock.tick(args.fps)  # Kontrolle der Frames pro Sekunde

if args.render:
    pygame.quit()
env.close()  # Umgebung sauber schließen
