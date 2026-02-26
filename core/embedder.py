import faiss
import os
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL

model = SentenceTransformer(EMBEDDING_MODEL)

def embed_chunks(chunks):

    texts = [c["text"] for c in chunks]
    vectors = model.encode(texts, convert_to_numpy=True)
    return vectors

def save_faiss_index(vectors, chunks, path):

    os.makedirs(path, exist_ok=True)

    dim = vectors.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(vectors)

    faiss.write_index(index, os.path.join(path, "index.faiss"))

    with open(os.path.join(path, "chunks.pkl"), "wb") as f:
        pickle.dump(chunks, f)

def load_faiss(path):

    index = faiss.read_index(os.path.join(path, "index.faiss"))

    with open(os.path.join(path, "chunks.pkl"), "rb") as f:
        chunks = pickle.load(f)

    return index, chunks