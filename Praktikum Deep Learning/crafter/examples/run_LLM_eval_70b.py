import ollama
import regex
import json
import random
import transformers
import torch

model_id = "meta-llama/Meta-Llama-3-70B-Instruct"

pipeline = transformers.pipeline(
    "text-generation",
    model=model_id,
    model_kwargs={"torch_dtype": torch.bfloat16},
    device_map="auto",
)
terminators = [
    pipeline.tokenizer.eos_token_id,
    pipeline.tokenizer.convert_tokens_to_ids("<|eot_id|>")
]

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

JSON_REGEX = regex.compile(r'\{\{?(?:[^{}]|(?R))*\}\}?', regex.DOTALL)


class Llama3Agent:
    def __init__(self, action_space):
        self.action_space = action_space
        self._system_message = {"role": "system", "content": """You are in a game and want to make always water level, food level, energy level full. You can die if you hunger, thirsty, low energy, food/energy/water value of 9 means you're full, 0 means you are about to die. Try to make everything 9 out of 9. You have no benefit if for example food/water value is 9 and you eat/drink. You can eat/drink the food/water if you are at pos for example [x,y] and the food/water at [x+1,y] or [x-1,y] or [x,y-1] or [x,y+1]. Go to the position of the water/food. So you have to be one step away of it and then eat or drink. So get as close as possible. You can increase your energy if you sleep. You must supply your responses in the form of valid JSON objects. Your responses will specify which of the following actions you intend to take:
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
        }},
        {{
          "type": "drink"
        }},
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
        self._history = []
        self._cached_actions = []
    
    def extract_json(self, response: str):
      def replace_double_curly_with_curly(s: str) -> str:
        return s.replace('{{', '{').replace('}}', '}')
      
      # Basic cleanup.
      response = response.strip()

      # If the string ends in curly braces, we assume valid JSON.
      if response.startswith('{') and response.endswith('}'):
        return json.loads(replace_double_curly_with_curly(response))
      
      # Else we want to find the first occurrance of JSON.
      match = JSON_REGEX.search(response)
      print(match)
      if match:
          json_str = match.group(0)
          try:
              print(json_str)
              print(type(json_str))
              parsed_json = json.loads(replace_double_curly_with_curly(json_str))
              print("parsed")
              return parsed_json
          except json.JSONDecodeError as e:
              print(e)
              print("decode error")
              return None

      print("default none")
      return None
    
    def observe_environment_and_take_action(self, observation, info) -> int:
        # If there are still actions left.
        if len(self._cached_actions) > 0:
          return self._cached_actions.pop(0) - 1
      
        hunger, thirst, energy = info['food'], info['water'], info['energy']
        
        player_pos = list(info['player_pos'])
        cow_pos: list[tuple[int, int]] = info['cow_pos']
        water_pos: list[tuple[int, int]] = info['water_pos']
        closest_water = min(water_pos, key=lambda pos: abs(player_pos[0] - pos[0]) + abs(player_pos[1] - pos[1])) if water_pos else None
        
        if cow_pos and water_pos:
            description = f"You are on position {player_pos}. FOOD is on positions {cow_pos[0].tolist()}. WATER is on positions {closest_water}. Your food level is {hunger} out of 9. Your water level is {thirst} out of 9. Your energy level is {energy} out of 9."
        elif cow_pos:
            description = f"You are on position {player_pos}. Food is on positions {cow_pos[0].tolist()}. No water detected. Your food level is {hunger} out of 9. Your water level is {thirst} out of 9. Your energy level is {energy} out of 9."
        elif water_pos:
            description = f"You are on position {player_pos}. No food detected. Water is on positions {closest_water}. Your food level is {hunger} out of 9. Your water level is {thirst} out of 9. Your energy level is {energy} out of 9."
        else:
            description = f"You are on position {player_pos}. No food detected. No water detected. Your food status is {hunger} out of 9. Your water level is {thirst} out of 9. Your energy level is {energy} out of 9."

        # Construct the message space.
        user_messages = _keep_last_three_messages(self._history, 'user')
        assistant_messages = _keep_last_three_messages(self._history, 'assistant')
        messages = user_messages + assistant_messages + [self._system_message]
        # Add current human message.
        messages.append({"role": "user", "content": description})
        
        # Invoke LLM and get response.
        outputs = pipeline(
          messages,
          max_new_tokens=256,
          eos_token_id=terminators,
          do_sample=True,
          temperature=0.6,
          top_p=0.9,
        )
        print(outputs)
        exit(1)

        # Extract JSON message from response.
        try:
          raw_message = response['message']['content']
          message = self.extract_json(raw_message)
          
          print(f"RAW: {raw_message}")
          print(f"JSN: {message}")
          
          action = message.get("action", [{}])
          
          mapped_actions = []
          for action in action:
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
          
          self._cached_actions = mapped_actions
          return self._cached_actions.pop(0) - 1
        except Exception as e:
          print(e)
        
        # Noop
        print(f">>>>>>>>>>> RANDOM MOVE")
        return random.randint(0,3)


def _keep_last_three_messages(messages, role):
    # Filtere Messages to only get the last ones
    filtered_messages = [msg for msg in messages if msg['role'] == role][-3:]
    return filtered_messages
