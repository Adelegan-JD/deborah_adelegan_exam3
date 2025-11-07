import joblib
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import numpy as np
import pandas as pd





# Create the fastapi app
app = FastAPI()

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

# Define the Wine Properties
class WinePredictor(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar:float
    chlorides:float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density:float
    pH:float
    sulphates: float
    alcohol:float

# create the home page
@app.get('/')
def home():
    return{'Message':' Welcome to my Wine Predictor App'}


# create the post for the prediction
@app.post('/predict')
def predict(input: WinePredictor):
    features = np.array([[

        input.fixed_acidity,
        input.volatile_acidity,
        input.citric_acid, 
        input.residual_sugar, 
        input.chlorides,
        input.free_sulfur_dioxide, 
        input.total_sulfur_dioxide,
        input.density,
        input.pH,
        input.sulphates,
        input.alcohol
    ]])

    x_scaled = scaler.transform(features)
    prediction = model.predict(x_scaled)
    return f'The quality of prediction is {str(prediction[0])}'


