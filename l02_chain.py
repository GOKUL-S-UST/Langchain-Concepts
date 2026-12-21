"""LAYER 2 - Add an LLM: retriever | prompt | llm | StrOutputParser  (LCEL chain)"""
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from config import llm
from l01_rag import retriever

SYSTEM = "You are GarageGPT, Voltera Motors' assistant. Answer ONLY from this context:\n{context}"

prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", "{question}")])

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()          # AIMessage -> plain str
)

if __name__ == "__main__":
    print(rag_chain.invoke("How often should I service the Ridge and how much does it cost?"))
