from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib   

app = FastAPI(
    title="API Predicción de duracion",
    description="API que utiliza un modelo de machine learning para predecir la duración de una bateria segun uso",
    version="1.0"
)

modelo = joblib.load("modelo_ventas.pkl")
print("Modelo entrenado cargado correctamente")

class DatosEntrada(BaseModel):
    horas: int

@app.get("/")
def inicio():
    return{"mensaje":"API de prediccion funcionando"}

@app.post("/predecir")
def predecir(datos: DatosEntrada):
    entrada = pd.DataFrame({"horas": [datos.horas]})
    prediccion = modelo.predict(entrada).item()
    return {
        "horas": datos.horas,
        "duracion_estimada": round(prediccion, 2)
    }