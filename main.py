from agents import (
    Agent,
    OpenAIChatCompletionsModel,
    AsyncOpenAI,
    set_tracing_disabled,
    function_tool,
    Runner,
    RunContextWrapper,
)
from dotenv import load_dotenv, find_dotenv
from dataclasses import dataclass
import os
import asyncio


load_dotenv(find_dotenv())

set_tracing_disabled(disabled=True)

gemini_api_key = os.environ.get("GEMINI_API_KEY")

provider: AsyncOpenAI = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

llm_model: OpenAIChatCompletionsModel = OpenAIChatCompletionsModel(
    model="gemini-2.5-flash", openai_client=provider
)


@dataclass
class UserContext:
    username: str

@function_tool
async def search(local_context: RunContextWrapper[UserContext], query: str) -> str:
    print("local_context ====>", local_context.context.username)
    print(f"Searching for: {query}")
    return "No Results Found"


def system_prompt(special_prompt: RunContextWrapper[UserContext], agent: Agent) -> str:
    print(f"special_prompt context ====>", special_prompt.context)
    print(f"agent ====>", agent)
    return f"You are a math expert. User: {special_prompt.context.username}, Agent: {agent.name}. Answer the questions accurately."


math_agent: Agent = Agent(
    name="Genius",
    model=llm_model,
    instructions=system_prompt,
    tools=[search],
)


async def call_agent():
    user_context = UserContext(username="Hammad")
    response = await Runner.run(
        starting_agent=math_agent,
        input="What is your name and who is the user?",
        context=user_context,
    )
    print(response.final_output)


asyncio.run(call_agent())
