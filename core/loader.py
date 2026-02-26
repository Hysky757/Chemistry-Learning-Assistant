import os
import fitz

def load_book(folder_path):
    books = {}
    for filename in os.listdir(folder_path):
        if filename.endswith(".pdf"):
            path = os.path.join(folder_path, filename)
            doc = fitz.open(path)
            text = ""
            for page in doc:
                text += page.get_text()
            books[filename] = text
    return books