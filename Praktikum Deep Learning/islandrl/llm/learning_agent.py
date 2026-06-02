# Based on https://github.com/KhoomeiK/LlamaGym/tree/92d7827bc11a53441dcd6bcb4d2ddc6daeb542e0.
# License: MIT License
#
# Imported to prevent dependency conflicts with our code base, since the original code relies on older libraries than
# the ones we use.
# The code has been modified in some places, including adding type hints.

from abc import ABC, abstractmethod
from typing import List, Dict, TypedDict

import gymnasium as gym
import torch
from langchain_core.prompts.chat import ChatPromptValue
from transformers import PreTrainedModel, PreTrainedTokenizer
from trl import (
    PPOTrainer,
    PPOConfig,
    create_reference_model,
)
from peft import LoraConfig

from islandrl.utils.logging import log
from islandrl.llm import LangchainBaseAgent
from islandrl.utils.langchain import prompt_to_tuple_list


class CurrentBatch(TypedDict):
    queries: List[Dict[str, str]]
    responses: List[Dict[str, str]]
    rewards: List[float]


class CurrentEpisode(TypedDict):
    messages: List[Dict[str, str]]
    rewards: List[float]


class LearningLangchainAgent(LangchainBaseAgent, ABC):
    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizer, device: str,
                 generate_config_dict: dict[str, ...],
                 ppo_config_dict: dict[str, ...],
                 lora_config: LoraConfig):
        super().__init__()
        self._device = device
        self._model = model
        self._tokenizer = tokenizer

        self._ppo_config_dict = ppo_config_dict
        self._generate_config_dict = generate_config_dict

        self._lora_config = lora_config
        self._ppo_config = PPOConfig(*ppo_config_dict)
        self._ppo_trainer = PPOTrainer(config=ppo_config_dict, model=model, tokenizer=tokenizer)

        # Since we want to make the training process at least somewhat efficient, we need to keep track of the
        # current batch of queries, responses, and rewards.
        self._current_batch: CurrentBatch = dict()
        self._current_episode: CurrentEpisode = dict()

    def act(self, observation: gym.core.ObsType):
        # We first need to construct the LLM prompt text from the observation.
        template_variables = self.format_observation(observation)
        template = self.get_prompt_template()
        prompt = template.invoke(template_variables)

        llm_response = self._invoke_llm(prompt)
        try:
            llm_response = self.get_output_parser().parse(llm_response)
            action = self.extract_action(llm_response)
        except Exception as e:
            return None

    def _invoke_llm(self, prompt: ChatPromptValue):
        tokenized_prompt = self._tokenizer.apply_chat_template(
            messages=prompt_to_tuple_list(prompt), tokenize=False, add_generation_prompt=True,
        )
        llm_input_tensor = self._tokenizer(tokenized_prompt, return_tensors="pt").to(self._device)
        llm_output_vectors = self._model.generate(
            inputs=llm_input_tensor.input_ids,
            generation_config=self._generate_config_dict,
        )
        llm_output_string = self._tokenizer.batch_decode(
            llm_output_vectors, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        print(llm_output_string)

    def assign_reward(self, reward: float):
        self._current_episode["rewards"].append(reward)


# Based on https://github.com/KhoomeiK/LlamaGym/tree/92d7827bc11a53441dcd6bcb4d2ddc6daeb542e0.
# License: MIT License
#
# Imported to prevent dependency conflicts with our code base, since the original code relies on older libraries than
# the ones we use.
# The code has been modified in some places, including adding type hints.
class Agent(ABC):
    def __init__(
            self, model: PreTrainedModel, tokenizer, device: str, generate_config_dict=None, ppo_config_dict=None
    ):
        if generate_config_dict is None:
            generate_config_dict = {
                "max_new_tokens": 32,
                "do_sample": True,
                "top_p": 0.6,
                "top_k": 0,
                "temperature": 0.9,
            }
        if ppo_config_dict is None:
            ppo_config_dict = {"batch_size": 16, "mini_batch_size": 16}

        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.generate_config_dict = generate_config_dict
        self.model_ref = create_reference_model(model)
        self.ppo_config = PPOConfig(**ppo_config_dict)
        self.ppo_trainer = PPOTrainer(self.ppo_config, model, self.model_ref, tokenizer)

        self.current_batch = {"queries": [], "responses": [], "rewards": []}

        self.current_episode_messages = [
            {
                "role": "system",
                "content": self.get_system_prompt(),
            }
        ]
        self.current_episode_rewards = []

    @abstractmethod
    def get_system_prompt(self) -> str:
        """Return the system prompt for the underlying LLM."""

    @abstractmethod
    def format_observation(self, observation: gym.core.ObsType) -> str:
        """Format the observation for the underlying LLM."""

    @abstractmethod
    def extract_action(self, response: str) -> gym.core.ActType:
        """Extract the action from the response of the underlying LLM."""

    def llm(self, messages: List[Dict[str, str]]) -> str:
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        generate_ids = self.model.generate(
            inputs=inputs.input_ids,
            **{
                key.split("/")[-1]: value
                for key, value in self.generate_config_dict.items()
            }
        )
        outputs = self.tokenizer.batch_decode(
            generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        response = outputs[0].split("[/INST]")[-1].strip()

        return response

    def act(self, observation):
        message = self.format_observation(observation)
        self.current_episode_messages += [{"role": "user", "content": message}]

        response = self.llm(self.current_episode_messages)
        try:
            action = self.extract_action(response)
        except Exception as e:
            return None

        self.current_episode_messages += [{"role": "assistant", "content": response}]
        return action

    def assign_reward(self, reward):
        self.current_episode_rewards.append(reward)

    def format_episode_for_ppo(self, messages, rewards):
        queries, responses = [], []
        for i in range(2, len(messages), 2):
            prompt = self.tokenizer.apply_chat_template(
                messages[: i + 1], tokenize=False, add_generation_prompt=False
            )
            conversation_chunks = prompt.split("[/INST] ")
            query = "[/INST] ".join(conversation_chunks[:-1]) + "[/INST] "
            response = conversation_chunks[-1]

            query = self.tokenizer(query, return_tensors="pt").input_ids[0]
            response = self.tokenizer(response, return_tensors="pt").input_ids[0]

            queries.append(query)
            responses.append(response)

        if all(reward == 0 for reward in rewards[:-1]):
            # if sparse rewards, give equal reward to all conversation turns
            per_turn_reward = rewards[-1] / (len(messages) / 2)
            rewards = [torch.tensor(per_turn_reward, dtype=torch.float16)] * len(
                queries
            )
        else:
            rewards = [torch.tensor(reward, dtype=torch.float16) for reward in rewards]

        return queries, responses, rewards

    def terminate_episode(self, train=True):
        log("finishing episode", training=train)

        if train:
            queries, responses, rewards = self.format_episode_for_ppo(
                self.current_episode_messages, self.current_episode_rewards
            )

        self.current_episode_messages = [
            {
                "role": "system",
                "content": self.get_system_prompt(),
            }
        ]
        self.current_episode_rewards = []

        if train:
            self.current_batch["queries"].extend(queries)
            self.current_batch["responses"].extend(responses)
            self.current_batch["rewards"].extend(rewards)

            if len(self.current_batch["queries"]) >= self.ppo_config.batch_size:
                train_stats = self.train_batch(
                    self.current_batch["queries"],
                    self.current_batch["responses"],
                    self.current_batch["rewards"],
                )
                return train_stats

        return {}

    def train_batch(self, batch_queries, batch_responses, batch_rewards):
        if len(batch_queries) > self.ppo_config.batch_size:
            queries = batch_queries[: self.ppo_config.batch_size]
            responses = batch_responses[: self.ppo_config.batch_size]
            rewards = batch_rewards[: self.ppo_config.batch_size]

            # keep the remainder for the next batch
            self.current_batch["queries"] = batch_queries[self.ppo_config.batch_size:]
            self.current_batch["responses"] = batch_responses[
                                              self.ppo_config.batch_size:
                                              ]
            self.current_batch["rewards"] = batch_rewards[self.ppo_config.batch_size:]
        else:
            queries, responses, rewards = batch_queries, batch_responses, batch_rewards
            self.current_batch = {"queries": [], "responses": [], "rewards": []}

        train_stats = self.ppo_trainer.step(queries, responses, rewards)
        torch.cuda.empty_cache()

        return train_stats
