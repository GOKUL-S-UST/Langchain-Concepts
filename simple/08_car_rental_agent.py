# Middleware (Hooks)
from langchain.chat_models import init_chat_model
llm = init_chat_model("google_genai:gemini-2.5-flash")   # needs GOOGLE_API_KEY
from langchain.agents import create_agent
from langchain.agents.middleware import AgentState, before_model, after_model, wrap_tool_call
from langchain.messages import ToolMessage
from langchain.tools import tool
from langgraph.runtime import Runtime

@tool
def rental_price(car_type: str, days: int) -> str:
    """Get the rental price for a car type (hatchback, sedan, suv)."""
    rates = {"hatchback": 1500, "sedan": 2500, "suv": 4000}
    return f"Rs {rates[car_type.lower()] * days}"         # crashes for unknown types

@before_model
def log_before(state: AgentState, runtime: Runtime) -> None:
    print(f"[before_model] sending {len(state['messages'])} messages")

@after_model
def log_after(state: AgentState, runtime: Runtime) -> None:
    print(f"[after_model] tool calls: {state['messages'][-1].tool_calls}")

@wrap_tool_call
def handle_tool_errors(request, handler):
    try:
        return handler(request)
    except Exception as e:
        return ToolMessage(f"Error: {e}. Available: hatchback, sedan, suv",
                           tool_call_id=request.tool_call["id"])

agent = create_agent(llm, tools=[rental_price], middleware=[log_before, log_after, handle_tool_errors])

result = agent.invoke({"messages": [{"role": "user", "content": "Rent a convertible for 3 days?"}]})
print(result["messages"][-1].text)
