"""LAYER 3 - Give the chain memory: ChatMessageHistory + RunnableWithMessageHistory"""
from operator import itemgetter
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from config import llm
from l01_rag import retriever
from l02_chain import SYSTEM, format_docs

# CHANGE 1: prompt gets a slot for past messages
prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

# CHANGE 2: input is now a dict {"question", "history"}, so pick "question" for the retriever
chain = (
    RunnablePassthrough.assign(context=itemgetter("question") | retriever | format_docs)
    | prompt | llm | StrOutputParser()
)

# CHANGE 3: one history object per session
store = {}
def get_history(session_id: str):
    return store.setdefault(session_id, InMemoryChatMessageHistory())

chat = RunnableWithMessageHistory(chain, get_history,
                                  input_messages_key="question", history_messages_key="history")

if __name__ == "__main__":
    cfg = {"configurable": {"session_id": "gokul"}}
    print(chat.invoke({"question": "Tell me about the Voltera Apex."}, config=cfg))
    print(chat.invoke({"question": "How often does it need servicing?"}, config=cfg))  # "it" = Apex
    print(store["gokul"].messages)
