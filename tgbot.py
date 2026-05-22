import asyncio
import os
import re
import warnings
import aiohttp
from aiogram import Bot, Dispatcher, types, F
from aiogram.filters import Command
from aiogram.types import FSInputFile
from groq import Groq
from dotenv import load_dotenv
from deep_translator import GoogleTranslator
from ai_engine import generate_3d


_old_init = aiohttp.ClientSession.__init__
def _patched_init(self, *args, **kwargs):
    kwargs['trust_env'] = True
    _old_init(self, *args, **kwargs)
aiohttp.ClientSession.__init__ = _patched_init

warnings.filterwarnings("ignore", category=FutureWarning)

load_dotenv()
API_TOKEN = os.getenv("TG_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

os.environ["HTTP_PROXY"] = "http://127.0.0.1:56032"
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:56032"

bot = Bot(token=API_TOKEN)
dp = Dispatcher()

client = Groq(api_key=GROQ_API_KEY)

def optimize_prompt(user_text):
    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "Translate to English keywords. Output ONLY keywords. Only 1-5 words with 1-2 adjectives"},
                {"role": "user", "content": user_text}
            ],
            temperature=0.5,
            timeout=5.0
        )
        result = completion.choices[0].message.content.strip()
        if len(result) > 2:
            return result
    except Exception as e:
        print(f"📡 Groq недоступен ({e}), переключаюсь на Google...")

    try:
        translated = GoogleTranslator(source='auto', target='en').translate(user_text)
        clean_prompt = re.sub(r'\d+', '', translated).lower().strip()
        return f"{clean_prompt}, 3d model"
    except:
        return user_text

@dp.message(Command("start"))
async def cmd_start(message: types.Message):

    start_text = (
        f"👋 Привет, {message.from_user.first_name}!\n\n"
        "🤖 Я бот для быстрой генерации 3D-моделей.\n\n"
        "**Как со мной работать:**\n"
        "Просто отправь мне текст на русском языке (например: *«красный деревянный стул»*). "
        "Я сам переведу его на английский, обогащу деталями и создам 3D-модель.\n\n"
        "Пример: Собака,30 -- это значит, что будет делаться собака на 30 итераций\n"
        "ℹ️ Для получения подробного руководства и настроек введи команду /help"
    )
    await message.answer(text=start_text, parse_mode="Markdown")

@dp.message(Command("help"))
async def cmd_help(message: types.Message):

    help_text = (
        "📖 **Подробное руководство пользователя**\n\n"
        "**1. Принцип работы системы:**\n"
        "• Текст пользователя обрабатывается языковой моделью Llama 3 (Groq API) для генерации точного технического промпта.\n"
        "• На основе промпта нейросеть Shap-E рассчитывает геометрию объекта.\n\n"
        "**2. Что вы получаете на выходе:**\n"
        "• `PNG-изображение` — быстрый предпросмотр модели с оптимального ракурса.\n"
        "• `OBJ-файл` — трехмерная полигональная сетка, которую можно импортировать в Blender, 3ds Max, Unity или Unreal Engine.\n\n"
        "**3. Рекомендации по вводу запросов:**\n"
        "• Пишите конкретно. Вместо *«что-то красивое»* пишите *«футуристичный синий меч»*.\n"
        "• Избегайте слишком абстрактных понятий — нейросеть лучше всего понимает физические объекты.\n\n"
        "**4. Возможные ограничения:**\n"
        "• Время генерации составляет от 1 до 20 минут в зависимости от загрузки сервера.\n"
        "• Если внешнее API перевода временно недоступно, бот запустит генерацию по вашему исходному тексту."
    )
    await message.answer(text=help_text, parse_mode="Markdown")
@dp.message(Command("Sergayvna"))
async def cmd_help(message: types.Message):

    joke_text = ("1. яка иктшником являешся без  братских обьятий(роботы, машины, информармитикой) не притрагивайся к воде \n"
    "2. яко видиш женщину окоянную остерегайся ее(фембои и с сюрпризом разрешаются)\n"
    "3. яко одежда и одеяло завоняют не умий ее в прачечной"
    "4. яко через deepseak пишеш в рай попадеш, яко через ии агентов пишеш жить будеш, яко сам код пишеш в ад попадеш"
    "5. яко на смену приехал 2 недели не смей проект трогать"
    "6. яко ведаеш имя тимлидера, не произноси его правильно с слух")
    await message.answer(text=joke_text, parse_mode="Markdown")
@dp.message(F.text)
async def handle_prompt(message: types.Message):
    user_input = message.text

    if "," in user_input:
        parts = user_input.split(",")
        text_to_process = parts[0].strip()
        steps = int(parts[1].strip()) if parts[1].strip().isdigit() else 16
    else:
        text_to_process = user_input.strip()
        steps = 16

    steps = min(max(steps, 1), 100)

    status_msg = await message.answer("🧠 Перевожу запрос...")
    

    optimized_prompt = optimize_prompt(text_to_process)
    await status_msg.edit_text(f"📝 Prompt: `{optimized_prompt}`\n⚙️ Steps: {steps}\n🎨 Генерирую 3D модель...")

    loop = asyncio.get_event_loop()
    try:

        obj_file, png_file = await loop.run_in_executor(None, generate_3d, optimized_prompt, steps)
        
        if png_file and os.path.exists(png_file):
            await message.answer_photo(FSInputFile(png_file), caption=f"📸 Визуализация: {optimized_prompt}")
        
        if obj_file and os.path.exists(obj_file):
            await message.answer_document(FSInputFile(obj_file), caption="📄 Ваша 3D модель (.obj)")
            
        await status_msg.delete()
    except Exception as e:
        await message.answer(f"❌ Ошибка генерации: {e}")

if __name__ == "__main__":
    token_display = f"{API_TOKEN[:10]}***" if API_TOKEN else "НЕ НАЙДЕН"
    print(f"🚀 Бот запущен (Токен: {token_display})")
    
    asyncio.run(dp.start_polling(bot))