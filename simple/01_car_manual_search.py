# Loaders -> Chunking -> Embeddings -> Vector Store -> Retriever
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore

docs = TextLoader("car_manual.txt", encoding="utf-8").load()                                    # Load
chunks = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50).split_documents(docs)  # Chunk
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")         # Embed
vector_store = InMemoryVectorStore.from_documents(chunks, embeddings)                           # Store
retriever = vector_store.as_retriever(search_kwargs={"k": 2})                                   # Retrieve

for doc in retriever.invoke("What does the engine warning light mean?"):
    print(doc.page_content, "\n---")
