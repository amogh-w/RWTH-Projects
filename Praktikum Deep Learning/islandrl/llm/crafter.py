from typing import Optional, Literal, Union

import gym
from langchain_core.output_parsers.base import BaseOutputParser
from langchain_core.output_parsers.json import JsonOutputParser
from langchain_core.prompts.base import BasePromptTemplate
from pydantic import BaseModel

from islandrl.llm.learning_agent import LearningLangchainAgent


class CrafterMoveAction(BaseModel):
    type: Literal["move"]
    direction: Literal["left", "right", "up", "down"]


class CrafterEatAction(BaseModel):
    type: Literal["eat"]


type Action = Union[CrafterMoveAction, CrafterEatAction]


class CrafterOutputModel(BaseModel):
    actions: list[Action]


class CrafterAgent(LearningLangchainAgent):
    def get_output_parser(self) -> BaseOutputParser:
        return JsonOutputParser(pydantic_object=CrafterOutputModel)

    def get_prompt_template(self) -> BasePromptTemplate:
        pass

    def format_observation(self, observation: gym.core.ObsType) -> dict[str, str]:
        pass

    def extract_action(self, response: CrafterOutputModel) -> Optional[gym.core.ActType]:
        pass
