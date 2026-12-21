"""BONUS 12 - Long-term memory: a Store that survives across conversations/threads"""
from dataclasses import dataclass
from uuid import uuid4
from langchain.agents import create_agent
from langchain.tools import ToolRuntime, tool
from langgraph.store.memory import InMemoryStore
from config import llm
from l04_agent import search_manual

@dataclass
class User:
    user_id: str

@tool
def save_preference(preference: str, runtime: ToolRuntime[User]) -> str:
    """Save a customer's car preference (budget, fuel type, family size...) for future chats."""
    runtime.store.put(("preferences", runtime.context.user_id), str(uuid4()), {"text": preference})
    return "Preference saved."

@tool
def get_preferences(runtime: ToolRuntime[User]) -> str:
    """Recall the customer's saved car preferences."""
    items = runtime.store.search(("preferences", runtime.context.user_id))
    return "\n".join(i.value["text"] for i in items) or "No saved preferences."

agent = create_agent(llm, tools=[search_manual, save_preference, get_preferences],
                     store=InMemoryStore(), context_schema=User,
                     system_prompt="Save any car preference the user mentions. Check saved preferences before recommending.")

def chat(q: str) -> str:   # no checkpointer -> every call is a brand-new conversation
    return agent.invoke({"messages": [{"role": "user", "content": q}]}, context=User("gokul"))["messages"][-1].text

print(chat("I prefer electric cars and my budget is under 15 lakh."))
print(chat("Recommend me a car."))     # new conversation, still remembers via the Store
