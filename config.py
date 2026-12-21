# export GOOGLE_API_KEY="..."  before running anything
from langchain.chat_models import init_chat_model
from langchain_huggingface import HuggingFaceEmbeddings

llm = init_chat_model("google_genai:gemini-2.5-flash", temperature=0)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
