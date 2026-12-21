"""LAYER 7 - Structured output: get Python objects instead of free text"""
from dataclasses import dataclass
from typing import Literal, TypedDict
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from config import llm
from l04_agent import tools

class CarRecommendation(BaseModel):           # Pydantic -> validated object
    model: Literal["Spark", "Ridge", "Apex"]
    price_lakh: float = Field(description="Ex-showroom price in lakh")
    in_stock: bool
    reason: str = Field(description="One-line reason")

class ServiceEstimate(TypedDict):             # TypedDict -> plain dict
    service: str
    cost_inr: int
    interval_km: int

@dataclass
class Diagnosis:                              # dataclass -> dataclass instance
    likely_issue: str
    severity: Literal["low", "medium", "high"]
    safe_to_drive: bool

# A) Agent + Pydantic: uses tools, THEN returns a typed object
rec_agent = create_agent(llm, tools=tools, response_format=CarRecommendation)
result = rec_agent.invoke({"messages": [{"role": "user", "content":
                          "Family of 6, budget 20 lakh, lots of highway trips. Which car?"}]})
print(result["structured_response"])

# B) Plain model + TypedDict
print(llm.with_structured_output(ServiceEstimate).invoke("Ridge hybrid service: 7,800 Rs every 10,000 km"))

# C) Agent (no tools) + dataclass
diag_agent = create_agent(llm, response_format=Diagnosis)
result = diag_agent.invoke({"messages": [{"role": "user", "content": "Grinding noise when braking at speed"}]})
print(result["structured_response"])
