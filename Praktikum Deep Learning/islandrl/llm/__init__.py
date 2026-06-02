from abc import ABC, abstractmethod
from typing import Optional

from langchain_core.prompts.base import BasePromptTemplate
from langchain_core.output_parsers.base import BaseOutputParser
from langchain_core.output_parsers.string import StrOutputParser
import gym


class LangchainBaseAgent(ABC):
    @abstractmethod
    def get_prompt_template(self) -> BasePromptTemplate:
        """
        Return the prompt template for the underlying LLM. This can be just a user prompt, just a system prompt are any
        combination of both, including examples.
        """

    def get_output_parser(self) -> BaseOutputParser:
        """
        Return the output parser for the underlying LLM. This is used to extract the action from the LLM response.
        """
        return StrOutputParser()

    @abstractmethod
    def format_observation(self, observation: gym.core.ObsType) -> dict[str, str]:
        """
        Format the observation.

        Returns:
            A dictionary containing the formatted observation. The dictionary entries are used as `langchain` template
            variables.
        """

    @abstractmethod
    def extract_action(self, response: any) -> Optional[gym.core.ActType]:
        """
        Extract the action from the response of the underlying LLM.

        Returns:
            The action to be taken in the environment, or `None` if the response is not valid.
        """
