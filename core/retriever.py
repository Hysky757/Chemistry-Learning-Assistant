import numpy as np
from core.embedder import model  # همان SentenceTransformer از embedder
import faiss

def embed_question(question):
    """
    تبدیل سوال به embedding با همان مدل کتاب‌ها
    خروجی: numpy array float32
    """
    vec = model.encode([question], convert_to_numpy=True)
    return vec.astype("float32")  # FAISS نیاز دارد

def retrieve(question, index, chunks, top_k=5):
    """
    جستجوی متن‌های مرتبط با سوال
    question: سوال کاربر
    index: FAISS index
    chunks: لیست متن‌های chunk شده (هر chunk دیکشنری با کلید text و book و pages)
    top_k: تعداد متن‌های مرتبط برای پاس دادن به LLM
    """
    q_vec = embed_question(question)
    D, I = index.search(q_vec, top_k)
    relevant_texts = [chunks[i] for i in I[0]]
    return relevant_texts