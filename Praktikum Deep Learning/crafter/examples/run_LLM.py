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
        start = response_text.index('{')
        end = response_text.rindex('}') + 1
        json_str = response_text[start:end]
        json.loads(json_str)  
        return json_str
    except ValueError as e:
        print("Error extracting JSON:", e)
        return "{}"  # Return an empty JSON object if braces are not found
    except json.JSONDecodeError as e:
        print("Wrong JSON format:", e)
        return "{\"error\": \"Wrong JSON format\"}"  # Return a JSON object indicating the error


###################### Memory for LLM #########################################################
def keep_last_three_messages(messages, role):
    # Filtere Messages to only get the last ones
    filtered_messages = [msg for msg in messages if msg['role'] == role][-3:]
    return filtered_messages


######################### getting action given the content #####################################
def get_action(messages):
    output = client.chat.completions.create(
        model="llama3-70b-8192",
      #  model = "llama3-8b-8192",
      #  model = "mixtral-8x7b-32768",
        messages=messages,
        max_tokens=150  # Adjusted to allow the model to generate a complete response
    )
    print(output.choices[0].message.content)
    json_part = extract_json(output.choices[0].message.content)
    response_json = json.loads(json_part)  # Parse the JSON part of the response
    
    ############# Need to correct later ##################################
    actions = response_json.get("action", [{}])
#     if len(actions) <=  1:
#         action_type = actions[0].get("type", "")
#     else: 
#         action_type = actions[1].get("type", "")
    #######################################################################
    mapped_actions = []
    # Define the action mapping based on the type
    action_mappings = {
        "move": {
            "left": 1,
            "right": 2,
            "up": 4,
            "down": 3
        },
        "eat": 5,
        "drink": 5,
        "sleep": 6
    }
#     print(action_type)
#     if action_type == "eat" or action_type == "drink":
#         return output.choices[0].message.content, action_mappings[action_type]
#     elif action_type == "move":
#         move_direction = response_json.get("action", [{}])[0].get("direction", "")
#         return output.choices[0].message.content, action_mappings["move"].get(move_direction, 0)
#     elif action_type == "sleep":
#         return output.choices[0].message.content, action_mappings[action_type]

#     return output.choices[0].message.content, 0  # Default to 0 if no valid action is found
    mapped_actions = []
    for action in actions:
        action_type = action.get("type", "")
        if action_type == "move":
            # Getting direction
            move_direction = action.get("direction", "")
            mapped_actions.append(action_mappings["move"].get(move_direction, 0))
        elif action_type in ["eat", "drink", "sleep"]:
            mapped_actions.append(action_mappings[action_type])
        else:
            # if no action known
            mapped_actions.append(0)
        
    return output.choices[0].message.content, mapped_actions
    

parser = argparse.ArgumentParser()
parser.add_argument('--outdir', default='logdir/crafter_noreward-random/0')
parser.add_argument('--steps', type=float, default=5)  # 1e6 -> 5 geändert
parser.add_argument('--render', action='store_true', help='Render the environment')
parser.add_argument('--fps', type=int, default=5, help='Frames per second for rendering')
args = parser.parse_args()

# Creatin Environment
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
    screen = pygame.display.set_mode((600, 600)) 
    clock = pygame.time.Clock()

# Message for the LLM, explaining game rul
system_messages = [
    {"role": "system", "content": """You are in a game and want to make always water level, food level, energy level full. You can die if you hunger, thirsty, low energy, food/energy/water value of 9 means you're full, 0 means you are about to die. Try to make everything 9 out of 9. You have no benefit if for example food/water value is 9 and you eat/drink. You can eat/drink the food/water if you are at pos for example [x,y] and the food/water at [x+1,y] or [x-1,y] or [x,y-1] or [x,y+1]. Go to the position of the water/food. So you have to be one step away of it and then eat or drink. So get as close as possible. You can increase your energy if you sleep. You must supply your responses in the form of valid JSON objects. Your responses will specify which of the following actions you intend to take:
    * Move (direction: "up", "down", "left", "right") [x,y] x for right/left, y for up/down
    * Eat (if you are one position next to the food)
    * Drink
    * Sleep
    Example: If you are at position [2,3] and want to move left, you will be at [1,3]. If you move right, you are at [3,3]. If you move up, you are at [2,4] and if you move down you are at [2,2].
    Here is an example of a valid response, but also explain shortly your decision and prefer multiple actions directly:
    {
      "action": [
        {{
          "type": "move",
          "direction": "right"
        }},
        {{
          "type": "eat"
        }}
        {{
          "type": "drink"
        }}
        {{
          "type": "sleep"
        }}
      ]
    }. 
    
    
    Do not drink if your water level is 9 out of 9. Do not eat or sleep aswell if it is 9 out of 9. But if it is below 9, do drink or eat. So for example, if your water level is 9. Do not drink and rather explore the environment.
    
    In generally if you can not find anything. Go in a certain direction for a long time, for example:
    
       {
      "action": [
        {{
          "type": "move",
          "direction": "left"
        }},
        {{
          "type": "move",
          "direction": "left"
        }},
         {{
          "type": "move",
          "direction": "left"
        }},
        {{
          "type": "move",
          "direction": "left"
        }},
        {{
          "type": "move",
          "direction": "left"
        }},
       {{
          "type": "move",
          "direction": "left"
        }}
      ]
    } If your position does not change, try an another direction."""}
]

# system_messages = [
#     {"role": "system", "content": """You are in a game and want to survive as long as possible. You can die if you hunger, thirsty, low energy, food/energy/water value of 9 means you're full, 0 means you are about to die. Try to make everything 9 out of 9. You have no benefit if for example food/water value is 9 and you eat/drink. You can eat/drink the food/water if you are right next to the food/water. The food is the cow.
    
#     For example you can not eat if:
    
#     ['Row 1: grass, grass, grass, grass, grass, grass, grass', 'Row 2: grass, grass, grass, grass, grass, grass, grass', 'Row 3: grass, grass, grass, grass, grass, grass, grass', 'Row 4: grass, grass, grass, grass, grass, grass, grass', 'Row 5: grass, grass, grass, Player, grass, grass, water', 'Row 6: grass, grass, grass, grass, Cow, water, water', 'Row 7: grass, grass, grass, grass, water, water, water', 'Row 8: grass, grass, grass, water, water, water, water', 'Row 9: grass, grass, grass, water, water, water, water'].
    
#     But can eat if you are next to the cow:
    
#     ['Row 1: grass, grass, grass, grass, grass, grass, grass', 'Row 2: grass, grass, grass, grass, grass, grass, grass', 'Row 3: grass, grass, grass, grass, grass, grass, grass', 'Row 4: grass, grass, grass, grass, grass, grass, grass', 'Row 5: grass, grass, grass, Player, cow, grass, water', 'Row 6: grass, grass, grass, grass, grass, water, water', 'Row 7: grass, grass, grass, grass, water, water, water', 'Row 8: grass, grass, grass, water, water, water, water', 'Row 9: grass, grass, grass, water, water, water, water']
#     ['Row 1: grass, grass, grass, grass, grass, grass, grass', 'Row 2: grass, grass, grass, grass, grass, grass, grass', 'Row 3: grass, grass, grass, grass, cow, grass, grass', 'Row 4: grass, grass, grass, grass, grass, grass, grass', 'Row 5: grass, grass, grass, Player, grass, grass, water', 'Row 6: grass, grass, grass, grass, Cow, water, water', 'Row 7: grass, grass, grass, grass, water, water, water', 'Row 8: grass, grass, grass, water, water, water, water', 'Row 9: grass, grass, grass, water, water, water, water']
    
#     ect.
    
#     * Move (direction: "up", "down", "left", "right")
#     * Eat (if you are one position next to the cow)
#     * Drink
#     * Sleep
#     Here is an example of a valid response, but also explain shortly your decision and prefer multiple actions directly:
#     {
#       "action": [
#         {{
#           "type": "move",
#           "direction": "right"
#         }},
#         {{
#           "type": "eat"
#         }}
#         {{
#           "type": "drink"
#         }}
#         {{
#           "type": "sleep"
#         }}
#       ]
#     }. Do not drink if your water level is 9 out of 9. Do not eat or sleep aswell if it is 9 out of 9. Instead, search more for other stuffs where your level is low, e.g. food or just sleep. For example if water is full and water is next to and only drink water if the water level is below 9. Rather explore and go far away from the water to find food ect."""}
# ]

messages = system_messages

while step < args.steps:
    #Skipping first step
    if step == 0:
        cow_pos = []
        player_pos = []
        water_pos = []
        hunger = 1
        thirst = 1
        energy = 1
    
    if done:
        env.reset()
        done = False
        obs, _, done, info = env.step(0)
    
#     #Calculation of closest water position
    closest_water = min(water_pos, key=lambda pos: abs(player_pos[0] - pos[0]) + abs(player_pos[1] - pos[1])) if water_pos else None
    
#    giving player position and cow position to the LLM. Say food instead of cow.
    water_pos_formatted = ' or '.join([f"[{x},{y}]" for x, y in water_pos])
    if cow_pos and water_pos:
        description = f"You are on position {player_pos}. FOOD is on positions {cow_pos[0].tolist()}. WATER is on positions {closest_water}. Your food level is {hunger} out of 9. Your water level is {thirst} out of 9. Your energy level is {energy} out of 9."
    elif cow_pos:
        description = f"You are on position {player_pos}. Food is on positions {cow_pos[0].tolist()}. No water detected. Your food level is {hunger} out of 9. Your water level is {thirst} out of 9. Your energy level is {energy} out of 9."
    elif water_pos:
        description = f"You are on position {player_pos}. No food detected. Water is on positions {closest_water}. Your food level is {hunger} out of 9. Your water level is {thirst} out of 9. Your energy level is {energy} out of 9."
    else:
        description = f"You are on position {player_pos}. No food detected. No water detected. Your food status is {hunger} out of 9. Your water level is {thirst} out of 9. Your energy level is {energy} out of 9."
        
#         ############################# Getting State ##################################
#     formatted_output = []
#     for index, row in enumerate(info['semantic_local']):
#         row_description = f"Row {index + 1}: " + ", ".join(row)
#         formatted_output.append(row_description)
#         state = formatted_output   
#         ##############################################################################
    
#     description = f"Your current view of the game: {state}. Your food level is {hunger} out of 9. Your water level is {thirst} out of 9. Your energy level is {energy} out of 9."

    
    
    # Keep last content
    user_messages = keep_last_three_messages(messages, 'user')
    assistant_messages = keep_last_three_messages(messages, 'assistant')
    messages = user_messages + assistant_messages + system_messages

    
    messages.append({"role": "user", "content": description})
    output, actions = get_action(messages)
    messages.append({"role": "assistant", "content": output})
    print("Prompt: ", description)
    print("Action decision: ", actions)
    print("Output of LLM: ", output)
    for action in actions: 
        obs, _, done, info = env.step(action)
    #    print(obs)
    #    print(info['semantic_local'])
        
        
        is_sleeping = info['sleeping']
        # Check if sleeping, LLM can not take action then
        while is_sleeping:
            obs, _, done, info = env.step(0)
            print("Player is sleeping")
            is_sleeping =  info['sleeping']
            # Rendering
            if args.render:
                image = env.render(size=(600, 600))  
                surface = pygame.surfarray.make_surface(image.transpose((1, 0, 2)))
                screen.blit(surface, (0, 0))
                pygame.display.flip()
                clock.tick(args.fps) 
        # Rendering        
        if args.render:
            image = env.render(size=(600, 600))  
            surface = pygame.surfarray.make_surface(image.transpose((1, 0, 2)))
            screen.blit(surface, (0, 0))
            pygame.display.flip()
            clock.tick(args.fps)  
    # extracting positions
    cow_pos = info['cow_pos']
    player_pos = info['player_pos']
    water_pos = info['water_pos']
    # extracting hunger, thirst, energy level
    hunger = info['food']
    thirst = info['water']
    energy = info['energy']
    step += 1
#    print("Cow position", cow_pos)
#   print("Player position", player_pos)
#    print("Water position", water_pos)
#    print("Hunger", hunger)
#    print("Thirst", thirst)
#    print("Energy", energy)
    bar.update(1)
 #   print("OBSERVATION", len(obs))
#    print(info['semantic_local'].shape)
  

#     Rendering    
#     if args.render:
#         image = env.render(size=(600, 600))  
#         surface = pygame.surfarray.make_surface(image.transpose((1, 0, 2)))
#         screen.blit(surface, (0, 0))
#         pygame.display.flip()
#         clock.tick(args.fps)

if args.render:
    pygame.quit()
env.close()  # Closing Environment
