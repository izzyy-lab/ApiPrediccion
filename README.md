# API de Predicción de Duración de Batería

API construida con **FastAPI** que usa un modelo de **regresión lineal** (scikit-learn) para estimar cuántas horas dura la batería de un celular según las horas de uso diario.

## Estructura

```
├── main.py              # API (FastAPI)
├── modelo_ventas.pkl    # Modelo entrenado (LinearRegression, guardado con joblib)
└── requirements.txt     # Dependencias
```

## Requisitos

- Python 3.10 o superior

## Instalación

```bash
git clone https://github.com/izzyy-lab/ApiPrediccion.git
cd ApiPrediccion
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Ejecución

```bash
uvicorn main:app --reload
```

La API queda disponible en `http://127.0.0.1:8000`.
La documentación interactiva (Swagger) está en `http://127.0.0.1:8000/docs`.

## Endpoints

### `GET /`

Verifica que la API esté funcionando.

```json
{ "mensaje": "API de prediccion funcionando" }
```

### `POST /predecir`

Recibe las horas de uso diario y devuelve la duración estimada de la batería.

**Solicitud**

```json
{ "horas": 7 }
```

**Respuesta**

```json
{ "horas": 7, "duracion_estimada": 8.26 }
```

Ejemplo con `curl`:

```bash
curl -X POST http://127.0.0.1:8000/predecir \
  -H "Content-Type: application/json" \
  -d '{"horas": 7}'
```

## El modelo

- **Tipo:** regresión lineal simple.
- **Entrada:** `horas` — horas de uso diario del celular.
- **Salida:** duración estimada de la batería, en horas.
- Entrenado con un conjunto pequeño de datos de ejemplo (1 a 8 horas de uso), así que las predicciones fuera de ese rango son poco fiables.

## Tecnologías

FastAPI · Uvicorn · Pydantic · pandas · scikit-learn · joblib
