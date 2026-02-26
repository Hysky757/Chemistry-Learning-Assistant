import os
from dotenv import load_dotenv
load_dotenv()

LLM_MODEL = "gpt-3.5-turbo"
MAX_TOKENS = 2048
VECTOR_STORE_PATH = "vector_store"
BOOKS_PATH = "books"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")