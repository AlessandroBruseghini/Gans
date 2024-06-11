from fastapi import FastAPI, responses, BackgroundTasks
from mod import get_noise, create_img

from pathlib import Path

 

MODEL_PATH = Path("gan_lab/models")

MODEL_NAME = "model01_28x28x1.pth"
MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME

app = FastAPI()


@app.get('/')
async def get_img(background_tasks: BackgroundTasks):
    img_buf = create_img(MODEL_SAVE_PATH)

    bufContents: bytes = img_buf.getvalue()
    background_tasks.add_task(img_buf.close)
    headers = {'Content-Disposition': 'inline; filename="out.png"'}
    return responses.Response(bufContents, headers=headers, media_type='image/png')
