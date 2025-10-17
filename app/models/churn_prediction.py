import joblib
import numpy as np

model = joblib.load("app/ML/churn_model.pkl")
scaler = joblib.load("app/ML/scaler.pkl")

def churn_predict(data):

    values = np.array([[
        data.gender,
        data.SeniorCitizen,
        data.Partner,
        data.Dependents,
        data.tenure,
        data.PhoneService,
        data.MultipleLines,
        data.InternetService,
        data.OnlineSecurity, 
        data.OnlineBackup,
        data.DeviceProtection,
        data.TechSupport,
        data.StreamingTV,
        data.StreamingMovies,
        data.Contract,
        data.PaperlessBilling,
        data.PaymentMethod,
        data.MonthlyCharges,
        data.TotalCharges
    ]])

    values = scaler.transform(values)
    
    prediction = model.predict(values)[0]
    prob = model.predict_proba(values)[0][prediction]

    return {
        "Churn Predicction" : "Yes" if int(prediction) == 1 else "No",
        "Prediction Of Output" : float(prob)
    }
