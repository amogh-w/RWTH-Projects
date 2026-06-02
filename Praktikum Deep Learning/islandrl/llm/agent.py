from typing import Optional

import gymnasium as gym
from abc import ABC, abstractmethod
from langchain_core.prompts.base import BasePromptTemplate


class LangchainGymnasiumAgent(ABC):
    """
    A basic LLM agent for `gymnasium` environments.

    This class is meant to be subclassed by the user to implement the necessary methods for bridging between an LLM and
    a Gymnasium environment.
    """

    @abstractmethod
    def get_prompt_template(self) -> BasePromptTemplate:
        """
        Return the prompt template for the underlying LLM. This can be just a user prompt, just a system prompt are any
        combination of both, including examples.
        """

    @abstractmethod
    def format_observation(self, observation: gym.core.ObsType) -> dict[str, str]:
        """
        Format the observation.

        Returns:
            A dictionary containing the formatted observation. The dictionary entries are used as `langchain` template
            variables.
        """

    @abstractmethod
    def extract_action(self, response: str) -> Optional[gym.core.ActType]:
        """
        Extract the action from the response of the underlying LLM.

        Returns:
            The action to be taken in the environment, or `None` if the response is not valid.
        """
