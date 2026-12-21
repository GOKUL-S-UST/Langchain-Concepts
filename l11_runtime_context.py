"""BONUS 11 - Runtime context: pass per-user data (not from the LLM) into tools & prompt"""
from dataclasses import dataclass
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain.tools import ToolRuntime, tool
from config import llm
from l04_agent import search_manual

@dataclass
class Customer:                    # who is logged in - comes from YOUR app, not the LLM
    name: str
    owned_model: str
    odometer_km: int
    tier: str                      # "gold" or "standard"

@tool
def my_car_status(runtime: ToolRuntime[Customer]) -> str:
    """Get the logged-in customer's car and odometer reading."""
    c = runtime.context            # `runtime` is hidden from the LLM's tool schema
    return f"{c.name} owns a Voltera {c.owned_model} with {c.odometer_km} km on the odometer."

@dynamic_prompt                    # system prompt built per request
def personalised_prompt(request: ModelRequest) -> str:
    c = request.runtime.context
    perk = "Offer FREE pickup & drop for services." if c.tier == "gold" else ""
    return f"You are GarageGPT. You are talking to {c.name}. {perk}"

agent = create_agent(llm, tools=[search_manual, my_car_status],
                     middleware=[personalised_prompt], context_schema=Customer)

for customer in [Customer("Gokul", "Ridge", 19_200, "gold"), Customer("Arun", "Apex", 3_000, "standard")]:
    result = agent.invoke({"messages": [{"role": "user", "content": "Is my next service due soon?"}]},
                          context=customer)
    print(f"\n{customer.name}: {result['messages'][-1].text}")
