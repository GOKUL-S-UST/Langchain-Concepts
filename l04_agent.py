"""LAYER 4 - From fixed chain to AGENT: the LLM decides which tools to call"""
from langchain.agents import create_agent
from langchain.tools import tool
from config import llm
from l01_rag import retriever
from l02_chain import format_docs

INVENTORY = {"spark": 4, "ridge": 0, "apex": 2}

@tool
def search_manual(query: str) -> str:
    """Search Voltera manuals for car specs, prices, maintenance and warranty info."""
    return format_docs(retriever.invoke(query))          # our Layer-1 retriever is now a tool

@tool
def check_inventory(model: str) -> str:
    """Check how many units of a Voltera model (spark, ridge, apex) are in stock."""
    return f"{INVENTORY.get(model.lower(), 0)} units of {model} in stock"

@tool
def calculate_emi(price_lakh: float, down_payment_lakh: float, years: int, annual_rate: float = 9.0) -> str:
    """Calculate the monthly car-loan EMI in rupees."""
    p, r, n = (price_lakh - down_payment_lakh) * 1e5, annual_rate / 1200, years * 12
    return f"EMI: Rs {p * r * (1 + r) ** n / ((1 + r) ** n - 1):,.0f}/month"

@tool
def book_service(model: str, date: str, issue: str) -> str:
    """Book a service appointment at the Voltera service center."""
    return f"Booked {model} on {date} for '{issue}'. Ticket #VS-1042"

tools = [search_manual, check_inventory, calculate_emi, book_service]

agent = create_agent(
    llm,
    tools=tools,
    system_prompt="You are GarageGPT, Voltera Motors' assistant. Always use tools, never guess facts.",
)

if __name__ == "__main__":
    q = "Is the Apex in stock? If yes, what's my EMI with 5 lakh down payment over 5 years?"
    result = agent.invoke({"messages": [{"role": "user", "content": q}]})
    print(result["messages"][-1].text)
