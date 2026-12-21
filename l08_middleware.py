"""LAYER 8 - Middleware: hook into the agent loop (before/after model, around tools)"""
from langchain.agents import create_agent
from langchain.agents.middleware import (AgentState, ModelCallLimitMiddleware,
                                         after_model, before_model, wrap_tool_call)
from langchain.messages import AIMessage, ToolMessage
from langgraph.runtime import Runtime
from config import llm
from l04_agent import tools

@before_model                                   # runs before EVERY model call
def log_calls(state: AgentState, runtime: Runtime) -> None:
    print(f"[before_model] sending {len(state['messages'])} messages to the LLM")

@after_model(can_jump_to=["end"])               # runs after EVERY model call
def no_competitors(state: AgentState, runtime: Runtime) -> dict | None:
    last = state["messages"][-1]
    if any(brand in last.text.lower() for brand in ["tesla", "tata", "mahindra", "hyundai"]):
        # same id => REPLACE the message instead of appending
        return {"messages": [AIMessage("I can only discuss Voltera cars.", id=last.id)], "jump_to": "end"}
    return None

@wrap_tool_call                                 # wraps EVERY tool execution
def safe_tools(request, handler):
    print(f"[tool] {request.tool_call['name']}({request.tool_call['args']})")
    try:
        return handler(request)
    except Exception as e:                      # e.g. EMI with years=0 -> ZeroDivisionError
        return ToolMessage(f"Tool failed: {e}. Ask the user for valid input.",
                           tool_call_id=request.tool_call["id"])

agent = create_agent(
    llm, tools=tools,
    middleware=[log_calls, no_competitors, safe_tools, ModelCallLimitMiddleware(run_limit=5)],
)

if __name__ == "__main__":
    for q in ["EMI on a 12.5 lakh Spark, 2 lakh down, over 0 years?",
              "Is the Voltera Spark better than a Tesla Model 3?"]:
        print(agent.invoke({"messages": [{"role": "user", "content": q}]})["messages"][-1].text, "\n")
