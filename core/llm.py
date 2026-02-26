# core/llm.py
import os
from dotenv import load_dotenv
from openai import OpenAI
from config import LLM_MODEL, MAX_TOKENS

# لود فایل .env
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY در فایل .env پیدا نشد!")

client = OpenAI(api_key=api_key)

def generate_answer(passages, question, max_tokens=MAX_TOKENS):
    """
    generate_answer برای پاسخ‌دهی به سوال شیمی با استفاده از متن کتاب‌ها
    passages: لیست متن‌های مرتبط (هر عنصر دیکشنری با کلید text)
    question: سوال کاربر
    max_tokens: حداکثر طول پاسخ
    """

    # ساخت context از متون مرتبط
    context = "\n\n".join([p["text"] for p in passages])

    # پرامپت سیستم
    system_prompt = """
تو یک معلم حرفه‌ای شیمی دبیرستان هستی.

قوانین مهم:
- بر اساس متن داده شده پاسخ بده.
- اگر متن کامل جواب را ندارد، بهترین پاسخ علمی بده.
- پاسخ را مرحله‌به‌مرحله توضیح بده.
- واکنش‌های شیمیایی را موازنه کن.
- محاسبات را با فرمول و جایگذاری نشان بده.
- توضیح ساده و قابل فهم برای دانش‌آموز بده.
- فقط از منابع ارائه شده استفاده کن اما اگر جواب مشخص نیست، خودت بهترین توضیح علمی بده.
"""

    # پرامپت کاربر
    user_prompt = f"""
متن کتاب‌های مرتبط:
{context}

سوال دانش‌آموز:
{question}
"""

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=max_tokens
        )

        return response.choices[0].message.content

    except Exception as e:
        return f"❌ خطا در ارتباط با مدل: {str(e)}"