"""
Basic llm prompting template to get first experiences on how to work with LLMs.
Used to figure out parsing, prompting and everything else related to LLMs.

Script used for the Banana environment navigation analysis.
"""

import dataclasses
from dataclasses import dataclass, field
from typing import Optional

import gymnasium as gym
import tyro
from langchain_community.llms.ollama import Ollama
from langchain_core.language_models.llms import BaseLLM
from langchain_core.output_parsers import StrOutputParser

from islandrl.cli import CommonArgs
from islandrl.env.banana import register_envs
from islandrl.llm.agent import LangchainGymnasiumAgent
from islandrl.utils.logging import measure, configure_logger, log


@dataclass
class Args(CommonArgs):
    llm_model: str = "llama3"
    """The LLM model to use. The model name depends on the model provider."""

    llm_provider: str = "ollama"
    """
    The LLM model provider to use. Typically one of "ollama" or "chatgpt".
    
    Note that providers might need a custom configuration and code implementation. Throws an error on unknown providers.
    """

    agent: Optional[str] = None
    """The agent class to use."""

    agent_args: list[...] = field(default_factory=lambda: [])
    """Optional arguments passed to the agent."""
    agent_kwargs: dict[str, ...] = field(default_factory=lambda: {})
    """Optional kwargs passed to the agent."""

    reprompt_if_invalid_action: bool = True
    """Whether to reprompt the user if the action is invalid."""

    def __post_init__(self):
        if self.agent is None:
            raise ValueError("agent is required.")


def main():
    args = tyro.cli(Args)
    configure_logger(args.verbose)

    # Registers the Banana environment.
    register_envs()
    log("available environments", level="INFO", ids=list(gym.envs.registry.keys()))

    # Initialize `wandb`.
    if args.track:
        from islandrl.utils.wandb import init_wandb

        init_wandb(
            entity=args.wandb_entity,
            project=args.wandb_project_name,
            experiment=args.exp_name,
            job_type="eval",
            config=dataclasses.asdict(args),
        )

    agent: LangchainGymnasiumAgent = _create_agent(args.agent, args.agent_args, args.agent_kwargs)
    prompt = agent.get_prompt_template()
    llm = _create_model(args.llm_provider, args.llm_model)
    chain = prompt | llm | StrOutputParser()

    # Run the environment.
    size = 5
    env = gym.make(args.env_id, size=size)

    for episode in range(args.episodes):
        observation, _ = env.reset()
        done = False

        # These are really only required for logging.
        step = 0
        reward = 0.0
        truncated = False
        terminated = False
        actions = []

        while not done:
            step += 1

            log(f"processing step {step}", level="TRACE")
            prompt_variables = agent.format_observation(observation)
            log(f"current board:\n{prompt_variables['board']}", board=prompt_variables['board'])

            # We reprompt as long as we do not have a valid action.
            valid_action = False
            while not valid_action:
                with measure():
                    llm_response = chain.invoke(prompt_variables)

                # Parse and extract the action from the LLM response.
                valid_action = True
                action = agent.extract_action(llm_response)
                last_action = action

                if args.reprompt_if_invalid_action and action is None:
                    log("re-prompting because of invalid action", level="TRACE", response=llm_response)
                    valid_action = False

            log("current action", level="INFO", action=action, current_step=step, episode=episode)
            actions.append(action)
            observation, reward, terminated, truncated, info = env.step(action)

            if reward == 1:
                log("success", level="INFO")

            done = terminated or truncated

        # We log our result for the current episode.
        log("finished episode", level="INFO", actions=actions, reward=reward, steps=step, episode=episode,
            terminated=terminated, truncated=truncated, done=done)


def _create_agent(agent: str, *agent_args, **agent_kwargs):
    import importlib
    module_name, class_name = agent.rsplit(".", 1)
    Agent = getattr(importlib.import_module(module_name), class_name)
    return Agent(board_size=5)


def _create_model(provider: str, model: str) -> BaseLLM:
    if provider == "ollama":
        return _create_ollama_model(model)
    raise ValueError(f"unknown model provider: {provider}")


def _create_ollama_model(model: str) -> Ollama:
    return Ollama(model=model)


if __name__ == '__main__':
    main()
