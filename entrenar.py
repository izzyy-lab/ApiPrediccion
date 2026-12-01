# Importa las herramientas necesarias para manejar datos, crear gráficos y entrenar el modelo.
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score,mean_absolute_error

# Define las horas de uso y la duración de batería observada para cada registro.
datos = {
    "duracion": [18, 16, 15, 13, 11, 10, 8, 7],
    "horas": [1, 2, 3, 4, 5, 6, 7, 8]
}

# Crea una tabla con los datos y la muestra en pantalla.
df = pd.DataFrame(datos)
print(df)

# Separa la variable de entrada (horas) y el valor que se quiere predecir (duración).
x =df[["horas"]]
y = df["duracion"]

# Crea y entrena un modelo de regresión lineal con los datos.
modelo = LinearRegression()

modelo.fit(x, y)    

# Muestra la pendiente y el intercepto de la recta ajustada por el modelo.
print("Pendiente", modelo.coef_[0])
print("Intercepto", modelo.intercept_)

# Prepara un dato nuevo para consultar una predicción.
nuevo_dato = pd.DataFrame({
    "horas":[7]
    })

# Calcula las predicciones sobre los datos conocidos y evalúa el ajuste del modelo.
y_predicho = modelo.predict(x)

r2 = modelo.score(x, y)
mae = mean_absolute_error(y,y_predicho)
print("Error absoluto medio:", mae)
print("Coeficiente R²:", r2)

# Predice la duración de batería para el nuevo dato.
prediccion = modelo.predict(nuevo_dato)

# Grafica los datos reales y la línea estimada por la regresión.
plt.scatter(x, y)
plt.plot(x, modelo.predict(x), color="red")
plt.xlabel("Horas de uso diario")
plt.ylabel("Duración de batería (horas)")
plt.title("Duración de la batería de un celular")
plt.show()
# Imprime el resultado de la predicción.
print("La prediccion del consumo de 9 horas de uso es: ", prediccion[0])

joblib.dump(modelo, "modelo_ventas.pkl")
print ("\nModelo guardado como modelo_ventas.pkl")