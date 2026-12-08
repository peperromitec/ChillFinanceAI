from src.chillfinanceai.rag import buscar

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