# Long-term memory: Store (shared across conversations)
from langchain.chat_models import init_chat_model
llm = init_chat_model("google_genai:gemini-2.5-flash")   # needs GOOGLE_API_KEY
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langgraph.store.memory import InMemoryStore

@tool
def save_dream_car(car: str, runtime: ToolRuntime) -> str:
    """Save the user's dream car."""
    runtime.store.put(("users", "gokul"), "dream_car", {"car": car})
    return "Saved"

@tool
def get_dream_car(runtime: ToolRuntime) -> str:
    """Get the user's saved dream car."""
    item = runtime.store.get(("users", "gokul"), "dream_car")
    return item.value["car"] if item else "Not saved"

agent = create_agent(llm, tools=[save_dream_car, get_dream_car], store=InMemoryStore())

agent.invoke({"messages": [{"role": "user", "content": "My dream car is a Porsche 911."}]})
result = agent.invoke({"messages": [{"role": "user", "content": "What's my dream car?"}]})  # new conversation
print(result["messages"][-1].text)
