# Structured Output: Pydantic / TypedDict / dataclass
from langchain.chat_models import init_chat_model
llm = init_chat_model("google_genai:gemini-2.5-flash")   # needs GOOGLE_API_KEY
from dataclasses import dataclass
from typing import TypedDict
from pydantic import BaseModel, Field
from langchain.agents import create_agent

ad = "Selling my 2019 Honda City, 45,000 km driven, single owner, asking 7.5 lakh."

class CarPydantic(BaseModel):           # validated object
    brand: str
    model: str
    year: int
    price_lakh: float = Field(description="Price in lakh rupees")

class CarTypedDict(TypedDict):          # plain dict
    brand: str
    model: str
    year: int
    price_lakh: float

@dataclass
class CarDataclass:                     # dataclass object
    brand: str
    model: str
    year: int
    price_lakh: float

for schema in [CarPydantic, CarTypedDict, CarDataclass]:
    agent = create_agent(llm, response_format=schema)
    result = agent.invoke({"messages": [{"role": "user", "content": ad}]})
    print(result["structured_response"])
