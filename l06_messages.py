"""LAYER 6 - What's really flowing inside: Message types"""
from langchain.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from config import llm
from l04_agent import agent

# 1. Talk to the model with explicit messages (this is all "history" really is)
reply = llm.invoke([
    SystemMessage("You are a witty car mechanic. Reply in 2 lines."),
    HumanMessage("My brakes squeak."),
    AIMessage("Sounds like your brake pads are singing their farewell song."),
    HumanMessage("How much to fix it?"),
])
print(type(reply).__name__, "|", reply.text, "|", reply.usage_metadata)

# 2. Dissect an agent run: Human -> AI(tool_calls) -> Tool -> AI(final)
result = agent.invoke({"messages": [HumanMessage("Is the Ridge in stock?")]})
for m in result["messages"]:
    if isinstance(m, AIMessage) and m.tool_calls:
        print("AI   -> wants tools:", m.tool_calls)
    elif isinstance(m, ToolMessage):
        print(f"TOOL -> {m.name} (tool_call_id={m.tool_call_id}): {m.text}")
    else:
        print(f"{type(m).__name__} -> {m.text}")
