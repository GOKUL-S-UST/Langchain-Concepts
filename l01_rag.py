"""LAYER 1 - Load -> Chunk -> Embed -> Store -> Retrieve  (no LLM yet!)"""
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from config import embeddings

docs = DirectoryLoader("data", glob="*.md", loader_cls=TextLoader,
                       loader_kwargs={"encoding": "utf-8"}).load()                          # 1. Load
chunks = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50).split_documents(docs)  # 2. Chunk
vector_store = InMemoryVectorStore.from_documents(chunks, embeddings)                       # 3+4. Embed + Store
retriever = vector_store.as_retriever(search_kwargs={"k": 3})                               # 5. Retriever

if __name__ == "__main__":
    print(f"{len(docs)} docs -> {len(chunks)} chunks")
    print("Embedding size:", len(embeddings.embed_query("electric car")))
    for doc in retriever.invoke("How far can the Spark go on one charge?"):
        print("\n", doc.metadata["source"], "->", doc.page_content[:150])
