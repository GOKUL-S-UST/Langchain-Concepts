# create_agent + Tools
from langchain.chat_models import init_chat_model
llm = init_chat_model("google_genai:gemini-2.5-flash")   # needs GOOGLE_API_KEY
import math
from langchain.agents import create_agent
from langchain.tools import tool

@tool
def fuel_cost(distance_km: float, mileage_kmpl: float, fuel_price: float) -> str:
    """Calculate the fuel cost of a trip."""
    return f"Rs {distance_km / mileage_kmpl * fuel_price:.0f}"

@tool
def charging_stops(distance_km: float, ev_range_km: float) -> str:
    """Calculate how many charging stops an EV needs for a trip."""
    return f"{math.ceil(distance_km / ev_range_km) - 1} stops"

agent = create_agent(llm, tools=[fuel_cost, charging_stops], system_prompt="You are a road trip planner.")

result = agent.invoke({"messages": [{"role": "user", "content":
    "Bangalore to Goa is 560 km. Compare a petrol car (15 kmpl, Rs 102/l) vs an EV with 300 km range."}]})
print(result["messages"][-1].text)
