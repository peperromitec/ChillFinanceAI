
import os
import json
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


# 1. Estructura de cada recomendación
class Investment(BaseModel):

    instrumento: str = Field(
        description="Nombre del instrumento financiero"
    )

    monto: float = Field(
        description="Cantidad de dinero a invertir en MXN"
    )

    fecha_inversion: str = Field(
        description="Fecha propuesta en formato YYYY-MM-DD"
    )

    fecha_vencimiento: str = Field(
        description="Fecha de vencimiento estimada en formato YYYY-MM-DD"
    )

    rendimiento_estimado: float = Field(
        description="Rendimiento estimado porcentual"
    )

    nivel_riesgo: str = Field(
        description="Nivel de riesgo: bajo, medio o alto"
    )

    justificacion: str = Field(
        description="Explicación de por qué se propone esta inversión"
    )


# 2. Estructura general del portafolio
class InvestmentPlan(BaseModel):

    capital_total: float

    perfil: str

    horizonte_meses: int

    recomendaciones: list[Investment]

    efectivo_disponible: float

    explicacion_general: str

    advertencias: list[str]


# 3. Función que conecta con Gemini
def generar_plan_inversion(datos_usuario):

    prompt = f"""
    Actúa como un asistente de análisis financiero educativo
    especializado en instrumentos de inversión mexicanos.

    Analiza los siguientes datos del usuario:

    {json.dumps(datos_usuario, ensure_ascii=False)}

    Genera una propuesta de distribución del capital.

    REGLAS:
    - No inventes tasas de rendimiento actuales.
    - No presentes rendimientos como garantizados.
    - No afirmes conocer las fechas óptimas del mercado.
    - Utiliza fechas propuestas de inversión basadas en el
      horizonte y las necesidades de liquidez.
    - No superes el capital disponible.
    - Considera el perfil de riesgo.
    - Si no tienes información suficiente para recomendar
      un instrumento, indícalo en las advertencias.
    - Distingue entre rendimientos históricos, estimaciones
      e información confirmada.
    - Considera que el usuario invierte en pesos mexicanos.

    Devuelve una propuesta coherente con los datos proporcionados.
    """

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": InvestmentPlan
        }
    )

    return response.parsed.model_dump()
