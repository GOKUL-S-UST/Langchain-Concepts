"""BONUS 10 - Short-term memory for AGENTS: checkpointer + thread_id (replaces Layer 3 for agents)"""
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from config import llm
from l04_agent import tools

agent = create_agent(llm, tools=tools, checkpointer=InMemorySaver())

def ask(question: str, thread_id: str) -> str:
    config = {"configurable": {"thread_id": thread_id}}
    return agent.invoke({"messages": [{"role": "user", "content": question}]}, config)["messages"][-1].text

print(ask("I'm interested in the Apex.", thread_id="gokul"))
print(ask("Is it in stock and how often does it need service?", thread_id="gokul"))  # remembers "it"
print(ask("Is it in stock?", thread_id="new-customer"))                           # new thread = no memory

print(len(agent.get_state({"configurable": {"thread_id": "gokul"}}).values["messages"]), "messages saved")
