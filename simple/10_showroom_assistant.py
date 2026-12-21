# Agent memory: checkpointer + thread_id
from langchain.chat_models import init_chat_model
llm = init_chat_model("google_genai:gemini-2.5-flash")   # needs GOOGLE_API_KEY
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(llm, checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "customer-1"}}

agent.invoke({"messages": [{"role": "user", "content": "I want an SUV under 15 lakh."}]}, config)
result = agent.invoke({"messages": [{"role": "user", "content": "What was my budget?"}]}, config)
print(result["messages"][-1].text)     # remembers. A new thread_id starts with no memory.
