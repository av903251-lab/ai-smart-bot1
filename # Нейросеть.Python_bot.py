import asyncio
import logging
import torch
from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from transformers import GPT2LMHeadModel, GPT2Tokenizer

MODEL_NAME = "sberbank-ai/ruGPT3small_based_on_gpt2"

print("Загрузка нейросети (ruGPT-3)...")
tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)

model.eval()

API_TOKEN = 'Bot_Token_Here' #Замена на токен вашего бота
bot = Bot(token=API_TOKEN)
dp = Dispatcher()

def generate_ai_response(text):
    input_ids = tokenizer.encode(text, return_tensors="pt")
    
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_length=150,           # Максимальная длина ответа
            num_beams=2,              
            no_repeat_ngram_size=2,   
            temperature=0.7,          
            do_sample=True,
            top_k=50,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
    
    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    response = full_text[len(text):].strip() 
    
    if not response: 
        return "Сожалею, я не смог придумать ответ. Попробуй спросить иначе!"
    
    return response

@dp.message(Command("start"))
async def cmd_start(message: types.Message):
    await message.answer("Привет! Я твой карманный ИИ на базе GPT-3. Напиши мне что-нибудь, и я продолжу мысль.")

@dp.message()
async def handle_message(message: types.Message):
    await bot.send_chat_action(message.chat.id, action="typing")
    
    loop = asyncio.get_event_loop()
    try:
        ai_response = await loop.run_in_executor(None, generate_ai_response, message.text)
        await message.reply(ai_response)
    except Exception as e:
        await message.reply(f"Произошла ошибка при генерации: {e}")

async def main():
    print("Бот запущен!")
    await dp.start_polling(bot)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())