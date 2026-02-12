from fastapi import FastAPI
import uvicorn
from pydantic import BaseModel
import joblib
from pyexpat import features

avacado_app = FastAPI()

model = joblib.load('modelw.pkl')
scaler = joblib.load('scalerw.pkl')


class AvocadoSchema(BaseModel):
    firmness: float
    hue: int
    saturation: int
    brightness: int
    color_category: str
    sound_db: int
    weight_g: int
    size_cm3: int


@avacado_app.post('/')
async def predict(avocado: AvocadoSchema):
    avocado_dict = avocado.dict()

    new_color = avocado_dict.pop('color_category')
    color1_0 = [
        1 if new_color == 'green' else 0,
        1 if new_color == 'dark green' else 0,
        1 if new_color == 'purple' else 0,
    ]

    features = list(avocado_dict.values()) + color1_0
    scaled_data = scaler.transform([features])
    pred = model.predict(scaled_data)[0]
    if pred == 1:
        pred = 'Hard'
    elif pred == 2:
        pred = 'pre-conditioned'
    elif pred == 3:
        pred = 'breaking'
    elif pred == 4:
        pred = 'firm-ripe'
    else:
        pred = 'ripe'

    return {'predict': pred}


if __name__ == '__main__':
    uvicorn.run(avacado_app, host='127.0.0.1', port=8000)

