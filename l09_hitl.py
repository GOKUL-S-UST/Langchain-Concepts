"""LAYER 9 - Human-in-the-loop: pause before risky tools, let a human approve/edit/reject"""
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from config import llm
from l04_agent import tools

agent = create_agent(
    llm, tools=tools,
    middleware=[HumanInTheLoopMiddleware(interrupt_on={
        "book_service": {"allowed_decisions": ["approve", "edit", "reject"]},  # others auto-run
    })],
    checkpointer=InMemorySaver(),               # REQUIRED: state must be saved while paused
)

config = {"configurable": {"thread_id": "service-desk-1"}}  # resume uses the SAME thread
result = agent.invoke({"messages": [{"role": "user", "content":
                      "Book my Ridge for a brake check on 28 Dec"}]}, config)

decisions = []
for req in result["__interrupt__"][0].value["action_requests"]:
    print(f"\nAgent wants to call {req['name']} with {req['args']}")
    choice = input("approve / edit / reject? ").strip()
    if choice == "approve":
        decisions.append({"type": "approve"})
    elif choice == "edit":
        new_date = input("New date: ")
        decisions.append({"type": "edit", "edited_action": {"name": req["name"], "args": {**req["args"], "date": new_date}}})
    else:
        decisions.append({"type": "reject", "message": "Advisor rejected: slot unavailable."})

result = agent.invoke(Command(resume={"decisions": decisions}), config)
print(result["messages"][-1].text)
