import io
import base64
import time
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from PIL import Image
from ultralytics import YOLO
from google import genai

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# --- НАСТРОЙКИ ---
API_KEY = "AIzaSyAwL-6roA8Ehbpk9c_7CKt15l5lhaLjWR0"
client = genai.Client(api_key=API_KEY)
model = YOLO("best.pt")

# Перевод для интерфейса
TRANSLATION = {
    'Aluminium foil': 'Алюминиевая фольга',
    'Bottle': 'Бутылка (Напитки)',
    'Bottle cap': 'Крышка',
    'Broken glass': 'Битое стекло',
    'Can': 'Жестяная банка',
    'Carton': 'Картонная упаковка',
    'Cup': 'Стаканчик',
    'Lid': 'Крышка/Пленка',
    'Other litter': 'Прочий мусор',
    'Other plastic': 'Пищевой пластик',
    'Paper': 'Бумага',
    'Plastic bag - wrapper': 'Пакет / Обёртка',
    'Plastic bag & wrapper': 'Пластиковая упаковка',
    'Plastic container': 'Контейнер'
}

# Резервная база знаний (если API недоступно)
LOCAL_KNOWLEDGE = {
    'Картонная упаковка': 'Это многослойный материал (целлюлоза + полиэтилен). Он защищает напитки от света и воздуха, сохраняя их свежесть без консервантов.',
    'Пакет / Обёртка': 'Тонкая полимерная пленка. Она герметично закрывает продукт, защищая его от высыхания и попадания бактерий.',
    'Бутылка (Напитки)': 'Пищевой ПЭТ или стекло. Эти материалы химически нейтральны и не меняют вкус напитка при хранении.',
    'Жестяная банка': 'Алюминий с внутренним защитным слоем. Полностью блокирует ультрафиолет и кислород.'
}


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/result", response_class=HTMLResponse)
async def result_page(request: Request):
    return templates.TemplateResponse("result.html", {"request": request})


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    start_time = time.time()
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    # ПАРАМЕТРЫ ДЛЯ МАКСИМАЛЬНОЙ ДЕТЕКЦИИ
    # conf=0.15 — видит даже сомнительные объекты
    # iou=0.9 — видит одинаковые коробки, стоящие в ряд
    results = model.predict(source=image, conf=0.15, iou=0.9)
    res = results[0]

    found_rus_names = []
    detections = []

    for box in res.boxes:
        eng_name = model.names[int(box.cls[0])]
        rus_name = TRANSLATION.get(eng_name, eng_name)
        found_rus_names.append(rus_name)
        detections.append({
            "label": rus_name,
            "confidence": round(float(box.conf[0]) * 100, 1)
        })

    # ГЕНЕРАЦИЯ ОТЧЕТА
    ai_info = ""
    if found_rus_names:
        unique_items = list(set(found_rus_names))
        items_str = ", ".join(unique_items)

        try:
            prompt = f"Кратко (2 фразы) расскажи о составе и пользе для хранения еды этих материалов: {items_str}."
            # Пробуем получить ответ от Google
            response = client.models.generate_content(model="gemini-1.5-flash", contents=prompt)
            ai_info = response.text
        except:
            # Если квота превышена (ошибка 429), берем данные из нашей базы
            ai_info = "[Локальная база]: " + " ".join(
                [LOCAL_KNOWLEDGE.get(x, "Пищевой упаковочный материал.") for x in unique_items[:2]])
    else:
        ai_info = "Объекты не найдены. Попробуйте сменить ракурс."

    # Отрисовка рамок на фото
    res_plotted = res.plot()
    result_image = Image.fromarray(res_plotted[..., ::-1])
    img_io = io.BytesIO()
    result_image.save(img_io, format='JPEG')
    img_b64 = base64.b64encode(img_io.getvalue()).decode('utf-8')

    return {
        "detections": detections,
        "image": f"data:image/jpeg;base64,{img_b64}",
        "ai_advice": ai_info
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)