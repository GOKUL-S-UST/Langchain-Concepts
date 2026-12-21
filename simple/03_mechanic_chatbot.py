# ChatMessageHistory + RunnableWithMessageHistory
from langchain.chat_models import init_chat_model
llm = init_chat_model("google_genai:gemini-2.5-flash")   # needs GOOGLE_API_KEY
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a car mechanic. Diagnose problems by asking questions."),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
])
chain = prompt | llm | StrOutputParser()

store = {}
def get_history(session_id):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

mechanic = RunnableWithMessageHistory(chain, get_history,
                                      input_messages_key="input", history_messages_key="history")
config = {"configurable": {"session_id": "user-1"}}

while (q := input("You: ")) != "exit":
    print("Mechanic:", mechanic.invoke({"input": q}, config=config))
