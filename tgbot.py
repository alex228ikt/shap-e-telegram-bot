import asyncio
import os
import re
import warnings
from aiogram import Bot, Dispatcher, types, F
from aiogram.types import FSInputFile
from aiogram.client.session.aiohttp import AiohttpSession
from groq import Groq
from dotenv import load_dotenv
from deep_translator import GoogleTranslator
from ai_engine import generate_3d

# Игнорируем предупреждения от PyTorch про cuda.amp
warnings.filterwarnings("ignore", category=FutureWarning)

# Загрузка переменных
load_dotenv()
API_TOKEN = os.getenv("TG_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Настройка бота с длинным таймаутом (5 минут)
session = AiohttpSession(timeout=300)
bot = Bot(token=API_TOKEN, session=session)
dp = Dispatcher()

# Клиент Groq (создаем ПОСЛЕ load_dotenv)
client = Groq(api_key=GROQ_API_KEY)

def optimize_prompt(user_text):
    # Пытаемся через Groq
    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "Translate to English keywords. Output ONLY keywords. Only 1-3 words with 1-2 adjectives"},
                {"role": "user", "content": user_text}
            ],
            temperature=0.1,
            timeout=5.0
        )
        result = completion.choices[0].message.content.strip()
        if len(result) > 2:
            return result
    except Exception as e:
        print(f"📡 Groq недоступен ({e}), переключаюсь на Google...")

    # Если Groq не сработал — Google Translate
    try:
        translated = GoogleTranslator(source='auto', target='en').translate(user_text)
        clean_prompt = re.sub(r'\d+', '', translated).lower().strip()
        return f"{clean_prompt}, 3d model"
    except:
        return user_text

@dp.message(F.text)
async def handle_prompt(message: types.Message):
    user_input = message.text
    
    # Обработка ввода (текст, шаги)
    if "," in user_input:
        parts = user_input.split(",")
        text_to_process = parts[0].strip()
        steps = int(parts[1].strip()) if parts[1].strip().isdigit() else 16
    else:
        text_to_process = user_input.strip()
        steps = 16

    # Ограничиваем шаги для безопасности (чтобы сервер не сгорел)
    steps = min(max(steps, 1), 100)

    status_msg = await message.answer("🧠 Перевожу запрос...")
    
    # 1. Оптимизация
    optimized_prompt = optimize_prompt(text_to_process)
    await status_msg.edit_text(f"📝 Prompt: `{optimized_prompt}`\n⚙️ Steps: {steps}\n🎨 Генерирую 3D модель...")

    # 2. Генерация в отдельном потоке (чтобы не вешать бота)
    loop = asyncio.get_event_loop()
    try:
        # Запускаем тяжелую функцию
        obj_file, png_file = await loop.run_in_executor(None, generate_3d, optimized_prompt, steps)
        
        if png_file and os.path.exists(png_file):
            await message.answer_photo(FSInputFile(png_file), caption=f"📸 Визуализация: {optimized_prompt}")
        
        if obj_file and os.path.exists(obj_file):
            await message.answer_document(FSInputFile(obj_file), caption="📄 Ваша 3D модель (.obj)")
            
        await status_msg.delete()
    except Exception as e:
        await message.answer(f"❌ Ошибка генерации: {e}")

if __name__ == "__main__":
    print(f"🚀 Бот запущен (Токен: {API_TOKEN[:10]}***)")
    asyncio.run(dp.start_polling(bot))