# Runtime context: trusted app data passed into tools
from langchain.chat_models import init_chat_model
llm = init_chat_model("google_genai:gemini-2.5-flash")   # needs GOOGLE_API_KEY
from dataclasses import dataclass
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime

@dataclass
class Customer:
    name: str
    car: str

@tool
def my_car(runtime: ToolRuntime[Customer]) -> str:
    """Get the logged-in customer's car."""
    return runtime.context.car                 # 'runtime' is hidden from the LLM

agent = create_agent(llm, tools=[my_car], context_schema=Customer)
result = agent.invoke({"messages": [{"role": "user", "content": "Which engine oil suits my car?"}]},
                      context=Customer("Gokul", "Honda City 2019 petrol"))
print(result["messages"][-1].text)
