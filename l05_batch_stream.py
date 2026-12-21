"""LAYER 5 - Same chain & agent, new ways to RUN them: batch + stream"""
from l02_chain import rag_chain
from l04_agent import agent

# 1. BATCH - many inputs in parallel
questions = ["Range of the Spark?", "Battery warranty on the Ridge?", "Apex top speed?"]
for q, a in zip(questions, rag_chain.batch(questions, config={"max_concurrency": 3})):
    print(f"Q: {q}\nA: {a}\n")

# 2. STREAM a chain - tokens as they are generated
for chunk in rag_chain.stream("Summarise the Voltera Spark in 3 lines"):
    print(chunk, end="", flush=True)

msg = {"messages": [{"role": "user", "content": "Compare Spark vs Ridge price and check stock of both"}]}

# 3. STREAM agent STEPS - see each model / tool step as it finishes
for step in agent.stream(msg, stream_mode="updates"):
    for node, update in step.items():
        print(f"\n--- {node} ---")
        update["messages"][-1].pretty_print()

# 4. STREAM agent TOKENS - typing effect for the final answer
for token, metadata in agent.stream(msg, stream_mode="messages"):
    if metadata["langgraph_node"] == "model":
        print(token.text, end="", flush=True)
