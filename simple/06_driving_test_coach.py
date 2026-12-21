# Message Types: System / Human / AI / Tool
from langchain.chat_models import init_chat_model
llm = init_chat_model("google_genai:gemini-2.5-flash")   # needs GOOGLE_API_KEY
from langchain.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain.tools import tool

# System / Human / AI
messages = [
    SystemMessage("You are a driving instructor. Answer in one line."),
    HumanMessage("What does a yellow light mean?"),
    AIMessage("Slow down and prepare to stop."),        # a previous AI reply
    HumanMessage("And a flashing red light?"),
]
print(llm.invoke(messages).text)

# ToolMessage: the tool's result, sent back to the model
@tool
def traffic_fine(violation: str) -> str:
    """Get the fine for a traffic violation."""
    return "Rs 1000"

llm_with_tools = llm.bind_tools([traffic_fine])
messages = [HumanMessage("What's the fine for jumping a red light?")]
ai_msg = llm_with_tools.invoke(messages)                  # AIMessage containing tool_calls
messages.append(ai_msg)

for call in ai_msg.tool_calls:
    result = traffic_fine.invoke(call["args"])
    messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

print(llm_with_tools.invoke(messages).text)               # final answer
