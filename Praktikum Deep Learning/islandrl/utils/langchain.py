from langchain_core.prompts.chat import ChatPromptValue
from langchain_core.messages import BaseMessage


def prompt_to_tuple_list(prompt: ChatPromptValue) -> list[tuple[str, str]]:
    def prompt_value_to_tuple(message: BaseMessage):
        return message.type, message.content

    return list(map(prompt_value_to_tuple, prompt.messages))
