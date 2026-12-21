# Batch + Streaming
from langchain.chat_models import init_chat_model
llm = init_chat_model("google_genai:gemini-2.5-flash")   # needs GOOGLE_API_KEY
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

chain = ChatPromptTemplate.from_template("Give a 3-line review of the {car}.") | llm | StrOutputParser()

# Batch: many inputs, run in parallel
results = chain.batch([{"car": "Maruti Swift"}, {"car": "Tata Nexon EV"}, {"car": "BMW M3"}])
for r in results:
    print(r, "\n")

# Stream: print tokens as they arrive
for chunk in chain.stream({"car": "Porsche 911"}):
    print(chunk, end="", flush=True)
