from .rag import buscar
from .generador import llamarConReintentos, PROVEEDOR_LLM
from .grafo import grafoCompilado
from langchain_core.messages import HumanMessage

"""Prueba fuera de tema y en tema para la similitud de consultas"""
consultas = [
    "¿Cuáles son los factores de riesgo de CasitaInc?",
    "¿Cuáles fueron los ingresos de CasitaInc en 2025?",
    "¿Cuáles son los activos de ChillFinances?",
    "¿Cómo preparo una pizza?",
    "¿Cómo cuido una planta?",
    "¿Quién es Goku?",
    "¿Cuáles fueron los ingresos de CasitaInc en 2010?",
    "¿Qué tan rentable es CasitaInc?"
]

for consulta in consultas:
    resultado = buscar(consulta, k=3)

    print("\nConsulta:", consulta)
    print(resultado[["empresa", "titulo", "score"]])

"""Simulación de falla por tiempo de espera agotado"""
def apiPrueba():
    print("Intentando conectar con la API prueba...")
    raise TimeoutError("Tiempo de espera agotado")
try:
    llamarConReintentos(apiPrueba)
except TimeoutError:
    print("El servicio no está disponible. Intenta nuevamente en unos minutos.")

"""error que puede dar una api que no sea 503"""
class ErrorAPI(Exception):
    def __init__(self, codigo):
        self.code = codigo
#error 401
def apiClaveInvalida():
    print("Intentando conectar con la API prueba...")
    raise ErrorAPI(401)

try:
    llamarConReintentos(apiClaveInvalida)

except ErrorAPI as e:
    print("Error permanente:", e.code)

"""Pruebas de punto a punto 3 preguntas reales y una fuera de tema"""
consultasPuntaAPunta = [
    "¿Cuáles fueron los activos totales de FEMSA en septiembre de 2026?",
    "¿Cuáles fueron los ingresos de América Móvil en 2025?",
    "¿Cuál fue la utilidad neta de Walmart en 2025?",
    "¿Cómo preparo una pizza?"
]

for i, consulta in enumerate(consultasPuntaAPunta):

    resultado = grafoCompilado.invoke(
        {
            "consulta": consulta,
            "proveedor": PROVEEDOR_LLM,
            "k": 3,
            "messages": [HumanMessage(content=consulta)]
        },
        config={
            "configurable": {
                "thread_id": f"prueba_{i}"
            }
        }
    )
    print("Consulta:", consulta)
    print("Intención:", resultado["intencion"])
    print("Respuesta:", resultado["respuesta"])
    print("Fuentes:", resultado["fuentes"])
    print("Confianza:", resultado["confianza"])
    print("Se abstuvo:", resultado["se_abstuvo"])