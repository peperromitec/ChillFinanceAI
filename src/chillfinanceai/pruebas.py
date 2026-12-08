from .rag import buscar
from .generador import llamarConReintentos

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

def apiPrueba():
    print("Intentando conectar con la API prueba...")
    raise TimeoutError("Tiempo de espera agotado")
try:
    llamarConReintentos(apiPrueba)
except TimeoutError:
    print("El servicio no está disponible. Intenta nuevamente en unos minutos.")

class ErrorAPI(Exception):
    def __init__(self, codigo):
        self.code = codigo

def apiClaveInvalida():
    print("Intentando conectar con la API prueba...")
    raise ErrorAPI(401)

try:
    llamarConReintentos(apiClaveInvalida)

except ErrorAPI as e:
    print("Error permanente:", e.code)