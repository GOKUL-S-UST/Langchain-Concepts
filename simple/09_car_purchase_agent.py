# Human-in-the-Loop Middleware
from langchain.chat_models import init_chat_model
llm = init_chat_model("google_genai:gemini-2.5-flash")   # needs GOOGLE_API_KEY
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

@tool
def check_price(car: str) -> str:
    """Get the price of a car."""
    return "Rs 12 lakh"

@tool
def place_order(car: str, color: str) -> str:
    """Place a purchase order for a car."""
    return f"Order placed: {color} {car}"

agent = create_agent(
    llm, tools=[check_price, place_order],
    middleware=[HumanInTheLoopMiddleware(interrupt_on={"place_order": True})],  # pause only here
    checkpointer=InMemorySaver(),                                              # needed to pause/resume
)
config = {"configurable": {"thread_id": "order-1"}}

result = agent.invoke({"messages": [{"role": "user", "content": "Order a red Hyundai Creta"}]}, config)

request = result["__interrupt__"][0].value["action_requests"][0]
print("Agent wants to:", request["name"], request["args"])

if input("approve / reject: ") == "approve":
    decision = {"type": "approve"}
else:
    decision = {"type": "reject", "message": "Customer cancelled the order"}
# Third option: {"type": "edit", "edited_action": {"name": "place_order", "args": {"car": "...", "color": "blue"}}}

result = agent.invoke(Command(resume={"decisions": [decision]}), config)
print(result["messages"][-1].text)
