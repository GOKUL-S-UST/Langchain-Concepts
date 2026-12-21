# Chain + StrOutputParser
from langchain.chat_models import init_chat_model
llm = init_chat_model("google_genai:gemini-2.5-flash")   # needs GOOGLE_API_KEY
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("Write a catchy 2-line ad for the {car} aimed at {audience}.")
chain = prompt | llm | StrOutputParser()

print(chain.invoke({"car": "Mahindra Thar", "audience": "adventure lovers"}))
