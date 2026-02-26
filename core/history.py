import os
import json
import uuid

HISTORY_PATH = "chat_history"
os.makedirs(HISTORY_PATH, exist_ok=True)

def find_or_create_user(first_name, last_name):
    """بررسی وجود کاربر یا ایجاد کاربر جدید"""
    users_file = os.path.join(HISTORY_PATH, "users.json")
    users = {}
    if os.path.exists(users_file):
        with open(users_file, "r", encoding="utf-8") as f:
            users = json.load(f)

    # جستجو برای کاربر موجود
    for uid, info in users.items():
        if info["first_name"] == first_name and info["last_name"] == last_name:
            return uid

    # ایجاد کاربر جدید
    user_id = str(uuid.uuid4())
    users[user_id] = {"first_name": first_name, "last_name": last_name}
    with open(users_file, "w", encoding="utf-8") as f:
        json.dump(users, f, ensure_ascii=False, indent=2)
    return user_id

def create_conversation(user_id):
    """ایجاد مکالمه جدید"""
    return str(uuid.uuid4())

def save_chat(user_id, book, question, answer, conversation_id):
    """ذخیره مکالمه"""
    user_folder = os.path.join(HISTORY_PATH, user_id)
    os.makedirs(user_folder, exist_ok=True)
    file_path = os.path.join(user_folder, f"{conversation_id}.json")

    history = []
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            history = json.load(f)

    history.append({"book": book, "question": question, "answer": answer})

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

def load_history(user_id, conversation_id):
    """بارگذاری تاریخچه یک مکالمه"""
    file_path = os.path.join(HISTORY_PATH, user_id, f"{conversation_id}.json")
    if not os.path.exists(file_path):
        return []
    with open(file_path, "r", encoding="utf-8") as f:
        history = json.load(f)
    return [(h["book"], h["question"], h["answer"]) for h in history]

def get_user_conversations(user_id):
    """لیست مکالمات کاربر"""
    user_folder = os.path.join(HISTORY_PATH, user_id)
    if not os.path.exists(user_folder):
        return []
    conversations = []
    for file in os.listdir(user_folder):
        if file.endswith(".json"):
            conv_id = file.replace(".json", "")
            #
            with open(os.path.join(user_folder, file), "r", encoding="utf-8") as f:
                hist = json.load(f)
                first_question = hist[0]["question"] if hist else ""
            conversations.append((conv_id, first_question))
    return conversations

def delete_chat(user_id, conversation_id):
    """حذف یک مکالمه"""
    file_path = os.path.join(HISTORY_PATH, user_id, f"{conversation_id}.json")
    if os.path.exists(file_path):
        os.remove(file_path)