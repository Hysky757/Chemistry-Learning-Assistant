import sys
import os
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from core.loader import load_book
from core.splitter import chunk_text_with_metadata
from core.embedder import embed_chunks, save_faiss_index, load_faiss
from core.retriever import retrieve
from core.llm import generate_answer
from core.history import (
    save_chat,
    load_history,
    create_conversation,
    get_user_conversations,
    delete_chat,
    find_or_create_user
)
from config import VECTOR_STORE_PATH, BOOKS_PATH

st.set_page_config(page_title="🤖 معلم شیمی", layout="wide")


def main():

    # ورود/ثبت نام کاربر
    if "user_id" not in st.session_state:
        st.title("👋 خوش آمدید به معلم هوشمند شیمی")
        st.write("لطفاً مشخصات خود را وارد کنید:")

        first_name = st.text_input("نام")
        last_name = st.text_input("نام خانوادگی")

        if st.button("ورود / ثبت نام"):
            if not first_name.strip() or not last_name.strip():
                st.warning("لطفاً نام و نام خانوادگی خود را وارد کنید.")
                return

            user_id = find_or_create_user(first_name.strip(), last_name.strip())
            st.session_state.user_id = user_id
            st.session_state.first_name = first_name.strip()
            st.session_state.last_name = last_name.strip()
            st.session_state.conversation_id = create_conversation(user_id)
            st.session_state.messages = []
            st.rerun()
        return

    user_id = st.session_state.user_id
    first_name = st.session_state.get("first_name", "")
    last_name = st.session_state.get("last_name", "")

    st.title(f"🤖 معلم هوشمند شیمی | خوش آمدید {first_name} {last_name}")

    if "conversation_id" not in st.session_state:
        st.session_state.conversation_id = create_conversation(user_id)
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # بارگذاری کتاب‌ها
    books = load_book(BOOKS_PATH)
    if not books:
        st.warning("هیچ کتابی در پوشه یافت نشد!")
        st.stop()

    vector_folder = os.path.join(VECTOR_STORE_PATH, "chemistry_books")

    # ایجاد/لود FAISS
    if not os.path.exists(vector_folder):
        all_chunks = []
        for book_name, passages in books.items():
            chunks = chunk_text_with_metadata(passages)
            for c in chunks:
                c["book"] = book_name
            all_chunks.extend(chunks)

        embeddings = embed_chunks(all_chunks)
        save_faiss_index(embeddings, all_chunks, vector_folder)

    index, chunks = load_faiss(vector_folder)

    # تاریخچه کاربر در سایدبار
    st.sidebar.header("📚 تاریخچه شما")
    if st.sidebar.button("➕ چت جدید"):
        st.session_state.conversation_id = create_conversation(user_id)
        st.session_state.messages = []
        st.rerun()

    conversations = get_user_conversations(user_id)
    for conv_id, first_question in conversations:
        label = first_question if first_question else "🆕 مکالمه جدید"
        col1, col2 = st.sidebar.columns([4, 1])
        with col1:
            if st.button(label, key=f"conv_{conv_id}"):
                st.session_state.conversation_id = conv_id
                st.session_state.messages = []
                history = load_history(user_id, conv_id)
                for book, q, a in history:
                    st.session_state.messages.append({"role": "user", "content": q})
                    st.session_state.messages.append({"role": "assistant", "content": a})
                st.rerun()
        with col2:
            if st.button("❌", key=f"del_{conv_id}"):
                delete_chat(user_id, conv_id)
                st.session_state.messages = []
                st.rerun()

    # نمایش پیام‌ها با فونت بزرگ و راست‌چین
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(
                f"<div style='direction: rtl; text-align: right; font-size: 19px;'>{msg['content']}</div>",
                unsafe_allow_html=True
            )

    # ورودی سوال
    question = st.chat_input(
        "سوال شیمی بپرس...",
        key=f"chat_input_{st.session_state.conversation_id}"
    )

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.spinner("در حال پاسخ‌دهی..."):
            passages = retrieve(question, index, chunks, top_k=10)
            answer = generate_answer(passages, question)

        # بخش‌بندی پاسخ طولانی
        chunk_size = 5000
        for i in range(0, len(answer), chunk_size):
            part = answer[i:i+chunk_size]
            st.session_state.messages.append({"role": "assistant", "content": part})

        # ذخیره مکالمه
        save_chat(
            user_id,
            "chemistry_books",
            question,
            answer,
            st.session_state.conversation_id
        )
        st.rerun()


if __name__ == "__main__":
    main()