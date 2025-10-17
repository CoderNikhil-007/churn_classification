from fastapi import FastAPI
from app.models.input_customer import CustomerInput
from app.models.churn_prediction import churn_predict

app = FastAPI(title="Churn Classifier", version="1.0")

@app.get('/')
def home():
    return {'message' : 'Churn Classification using ML'}

@app.post('/predict_churn')
def predict(data : CustomerInput):
    return churn_predict(data)