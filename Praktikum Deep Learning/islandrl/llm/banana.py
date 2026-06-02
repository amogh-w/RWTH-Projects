import os.path
from abc import ABC
from typing import Optional

import gymnasium as gym
import numpy as np
from langchain.prompts import BasePromptTemplate, ChatPromptTemplate, SystemMessagePromptTemplate, PromptTemplate, \
    FewShotChatMessagePromptTemplate

from islandrl.env.banana import index_to_coord, LEFT, DOWN, RIGHT, UP
from islandrl.llm.agent import LangchainGymnasiumAgent


class _BaseBananaV1Agent(LangchainGymnasiumAgent, ABC):
    """Base class for all `langchain` LLM agents in the Banana environment."""

    VALID_ACTIONS: list[str] = ["left", "down", "right", "up"]

    def __init__(self, board_size: int):
        self._board_size = board_size

    def format_observation(self, observation: gym.core.ObsType) -> dict[str, str]:
        return {
            'board': _format_observation(observation, self._board_size),
            'size': self._board_size,
            'size_minus_1': self._board_size - 1,
        }

    def extract_action(self, response: str) -> Optional[gym.core.ActType]:
        print(f"response: {response}: {response.strip() in self.VALID_ACTIONS}")

        # We consider the first instance of the action string in the response.
        if not any(action in response for action in self.VALID_ACTIONS):
            return None
        indices = [response.find(action) for action in self.VALID_ACTIONS]
        first = min(index for index in indices if index > -1)

        res = {
            "l": LEFT,
            "d": DOWN,
            "r": RIGHT,
            "u": UP,
        }
        return res[response[first]]


class BasicBananaV1Agent(_BaseBananaV1Agent):
    def get_prompt_template(self) -> BasePromptTemplate:
        """
        Returns a basic LLM prompt that consists of a system message explaining the world and a chat message that only
        contains the board state as rendered by `format_observation`.
        """
        system_prompt_path = os.path.join("islandrl/experiments/week4/prompts/task-no-examples.txt")
        system_prompt = SystemMessagePromptTemplate.from_template_file(template_file=system_prompt_path,
                                                                       input_variables=["size"])
        chat_prompt = "{board}"
        return ChatPromptTemplate.from_messages(
            [
                system_prompt,
                chat_prompt
            ]
        )


class ExamplesBananaV1Agent(_BaseBananaV1Agent):
    # examples = [
    #     {
    #         "board": "P••••\n•••••\n•••••\n•••••\n••••B",
    #         "action": "right"
    #     },
    #     {
    #         "board": "•P•••\n•••••\n•••••\n•••••\n••••B",
    #         "action": "down"
    #     },
    #     {
    #         "board": "•••••\n•B•••\n•••••\n•••••\n••••P",
    #         "action": "up"
    #     },
    #     {
    #         "board": "•••••\n•••••\n•B•P•\n•••••\n•••••",
    #         "action": "left"
    #     }
    # ]
    # example_prompt = ChatPromptTemplate.from_messages([
    #     ("human", "{board}"),
    #     ("ai", "{action}"),
    # ])

    def get_prompt_template(self) -> BasePromptTemplate:
        system_prompt_path = os.path.join("islandrl/experiments/week4/prompts/task-examples.txt")
        system_prompt = SystemMessagePromptTemplate.from_template_file(template_file=system_prompt_path,
                                                                       input_variables=["size"])
        # example_prompts = FewShotChatMessagePromptTemplate(
        #     examples=self.examples,
        #     example_prompt=self.example_prompt,
        # )
        chat_prompt = "{board}"
        return ChatPromptTemplate.from_messages(
            [
                system_prompt,
                # example_prompts,
                chat_prompt,
            ]
        )


class CotBananaV1Agent(ExamplesBananaV1Agent):
    def extract_action(self, response: str) -> Optional[gym.core.ActType]:
        """This time we want to make sure that the final sentence is considered to contain the action."""

        def contains_exactly_one_action(value, lst) -> bool:
            return sum(elem in value for elem in lst) == 1

        print(f"response: {response}")
        response_segments = response.strip().rsplit('.')

        # If the last list segment is empty, we know that the response ended with a period. In that case the second last
        # segment is the last sentence.
        # If not, then the last segment is the last sentence.
        last_sentence = response_segments[-2] if response_segments[-1] == '' else response_segments[-1]

        # We now have to make sure that the last sentence contains an action. We simply do a search for either of the
        # action strings. If two are found, we return `None`, since the LLM did not make a final decision.
        if not contains_exactly_one_action(last_sentence, self.VALID_ACTIONS):
            return None

        # It does not really make a difference here. Or it shouldn't. Since the examples have one final sentence that
        # contains only one action. But just in case, we make sure to use the _last_ action keyword this time instead
        # of the first, since it matches the intent of the prompt better.
        indices = [last_sentence.find(action) for action in self.VALID_ACTIONS]
        first = max(index for index in indices if index > -1)

        res = {
            "l": LEFT,
            "d": DOWN,
            "r": RIGHT,
            "u": UP,
        }
        return res[last_sentence[first]]

    def get_prompt_template(self) -> BasePromptTemplate:
        system_prompt_path = os.path.join("islandrl/experiments/week4/prompts/task-with-cot.txt")
        system_prompt = SystemMessagePromptTemplate.from_template_file(template_file=system_prompt_path,
                                                                       input_variables=["size"])
        # example_prompts = FewShotChatMessagePromptTemplate(
        #     examples=self.examples,
        #     example_prompt=self.example_prompt,
        # )
        chat_prompt = "{board}"
        return ChatPromptTemplate.from_messages(
            [
                system_prompt,
                # example_prompts,
                chat_prompt,
            ]
        )


def _format_observation(observation: np.ndarray, size: int) -> str:
    board = np.full(shape=(5, 5), fill_value="•")
    board[index_to_coord(observation[0], size)] = "P"
    board[index_to_coord(observation[1], size)] = "B"
    return "\n".join(["".join(row) for row in board])
