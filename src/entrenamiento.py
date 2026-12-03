import pandas as pd
import random
import torch
import time
import matplotlib.pyplot as plt

from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq
from peft import LoraConfig, get_peft_model

CATEGORIAS = [
    "consulta",
    "comparacion",
    "calculo",
    "recomendacion",
    "conversacion"
]

CATEGORIAS = [
    "consulta",
    "comparacion",
    "calculo",
    "recomendacion",
    "conversacion"
]

DATOS = [
    # ---------------------------------------------------------------- consulta
    ("¿Cuáles son los ingresos de Bimbo?", "consulta"),
    ("Dame los factores de riesgo de FEMSA.", "consulta"),
    ("¿A qué sector pertenece Walmart?", "consulta"),
    ("Cuanto dinero gano Soriana el año pasado?", "consulta"),
    ("Quiero conocer la historia de Grupo México.", "consulta"),
    ("Muéstrame el balance general de Cemex.", "consulta"),
    ("¿Cuáles fueron los resultados financieros de Alfa en 2025?", "consulta"),
    ("Dime cuánto debe actualmente Televisa.", "consulta"),
    ("Necesito el informe anual de América Móvil.", "consulta"),
    ("¿Quién es el director general de Bimbo?", "consulta"),
    ("En qué países opera FEMSA?", "consulta"),
    ("Dame información sobre los dividendos de Banorte.", "consulta"),
    ("¿Cuál es el precio histórico de las acciones de Cemex?", "consulta"),
    ("Quiero saber cómo se financia Grupo México.", "consulta"),
    ("¿Cuáles son las principales fuentes de ingresos de Liverpool?", "consulta"),
    ("Enséñame el flujo de efectivo de Walmart.", "consulta"),
    ("Que sabes de la empresa Alsea?", "consulta"),
    ("¿Cuánto efectivo tiene Arca Continental?", "consulta"),
    ("Necesito conocer los activos y pasivos de Soriana.", "consulta"),
    ("¿Qué productos comercializa Gruma?", "consulta"),
    ("Dame los estados financieros de tres años de Bimbo.", "consulta"),
    ("¿Cuándo comenzó a cotizar esta empresa en bolsa?", "consulta"),
    ("¿Cuáles son los principales mercados de Cemex?", "consulta"),
    ("Quiero ver los resultados del segundo trimestre.", "consulta"),
    ("Oye, cuánto dinero tiene Banorte?", "consulta"),
    ("¿Qué riesgos regulatorios enfrenta América Móvil?", "consulta"),
    ("¿Cuánto reportó de utilidad neta Liverpool?", "consulta"),
    ("Explícame el modelo de negocio de FEMSA.", "consulta"),
    ("¿Esta empresa paga dividendos?", "consulta"),
    ("¿Cuál fue el gasto operativo de Alsea en 2024?", "consulta"),

    # ---------------------------------------------------------------- comparacion
    ("Compara los ingresos de Bimbo y FEMSA.", "comparacion"),
    ("¿Cuál de las dos empresas es más rentable?", "comparacion"),
    ("¿Quién tiene menos deuda, Walmart o Soriana?", "comparacion"),
    ("Dime las diferencias financieras entre Cemex y Grupo México.", "comparacion"),
    ("¿Quién vende más, Liverpool o Palacio de Hierro?", "comparacion"),
    ("Pon lado a lado los balances generales de Bimbo y Gruma.", "comparacion"),
    ("Que empresa tiene mas dinero Banorte o Inbursa?", "comparacion"),
    ("¿Cómo se posiciona Alsea frente a FEMSA?", "comparacion"),
    ("Contrasta los factores de riesgo de ambas empresas.", "comparacion"),
    ("¿Cuál tiene mayor liquidez?", "comparacion"),
    ("Compara el desempeño financiero de estas tres compañías.", "comparacion"),
    ("¿Quién salió mejor parado durante 2025?", "comparacion"),
    ("Quiero ver las diferencias entre los dividendos de Banorte e Inbursa.", "comparacion"),
    ("¿Cuál de estas empresas tiene más activos?", "comparacion"),
    ("Ordena estas empresas de mayor a menor utilidad neta.", "comparacion"),
    ("¿Bimbo tiene más deuda que Gruma?", "comparacion"),
    ("Dime cuál creció más durante los últimos tres años.", "comparacion"),
    ("¿Qué diferencias existen entre Walmart y Soriana?", "comparacion"),
    ("Hazme una tabla comparativa de sus resultados financieros.", "comparacion"),
    ("¿Quién tiene una mayor participación en el mercado?", "comparacion"),
    ("Compara el flujo de efectivo de Liverpool y Alsea.", "comparacion"),
    ("Entre Cemex y Grupo México, quién obtuvo mayores ganancias?", "comparacion"),
    ("¿Las dos empresas presentan los mismos riesgos?", "comparacion"),
    ("Quiero saber cuál tiene menores gastos operativos.", "comparacion"),
    ("¿Cómo se compara América Móvil con Televisa?", "comparacion"),
    ("¿Qué compañía presenta mejores indicadores de solvencia?", "comparacion"),
    ("Dime si FEMSA supera a Bimbo en ingresos.", "comparacion"),
    ("¿Cuál de las tres empresas tiene mayor capitalización?", "comparacion"),
    ("Quien tuvo un peor desempeño financiero este año?", "comparacion"),
    ("Muéstrame las diferencias en rentabilidad entre ambas compañías.", "comparacion"),

    # ---------------------------------------------------------------- calculo
    ("Calcula el margen neto de Bimbo.", "calculo"),
    ("¿Qué porcentaje crecieron los ingresos de FEMSA?", "calculo"),
    ("Calcula el rendimiento de estas acciones.", "calculo"),
    ("Obtén la razón de liquidez de Cemex.", "calculo"),
    ("¿Cuánto representa la deuda respecto a los activos?", "calculo"),
    ("Calcula el ROE de Banorte.", "calculo"),
    ("Saca el promedio de ingresos de los últimos tres años.", "calculo"),
    ("¿Cuánto aumentaron las ventas en términos porcentuales?", "calculo"),
    ("Si invierto 10000 pesos y gano 1200, cuál es mi rendimiento?", "calculo"),
    ("Necesito calcular el EBITDA con estos datos.", "calculo"),
    ("¿Cuál es la diferencia porcentual entre los ingresos de 2024 y 2025?", "calculo"),
    ("Calcula el margen operativo de Walmart.", "calculo"),
    ("Suma los ingresos de los cuatro trimestres.", "calculo"),
    ("Obtén el capital de trabajo de Soriana.", "calculo"),
    ("Cuanto es el 15 por ciento de las utilidades?", "calculo"),
    ("Calcula el retorno sobre los activos de Grupo México.", "calculo"),
    ("¿Cuántas acciones puedo comprar con 5000 pesos?", "calculo"),
    ("Determina la relación precio-beneficio de esta acción.", "calculo"),
    ("Calcula la tasa de crecimiento anual compuesta.", "calculo"),
    ("Si las ventas fueron 200 millones y los costos 150, cuánto queda?", "calculo"),
    ("Dime qué porcentaje de los ingresos corresponde a gastos.", "calculo"),
    ("Calcula el rendimiento por dividendos de Banorte.", "calculo"),
    ("¿Cuánto habría ganado si compraba estas acciones hace un año?", "calculo"),
    ("Obtén la diferencia entre activos y pasivos.", "calculo"),
    ("Calcula el valor presente neto de esta inversión.", "calculo"),
    ("Necesito saber el porcentaje de pérdida de mi inversión.", "calculo"),
    ("¿Cuánto dinero recibiría por 100 acciones con estos dividendos?", "calculo"),
    ("Calcula el punto de equilibrio con los costos proporcionados.", "calculo"),
    ("Saca la desviación estándar de los rendimientos históricos.", "calculo"),
    ("Si una acción sube de 80 a 95 pesos, cuánto aumentó porcentualmente?", "calculo"),

    # ---------------------------------------------------------------- recomendacion
    ("¿Me conviene invertir en Bimbo?", "recomendacion"),
    ("¿Qué acciones debería comprar?", "recomendacion"),
    ("¿Dónde debería invertir mis ahorros?", "recomendacion"),
    ("Tengo 5000 pesos, en qué empresa los invertirías?", "recomendacion"),
    ("¿Es buena idea comprar acciones de FEMSA?", "recomendacion"),
    ("Recomiéndame empresas mexicanas para invertir a largo plazo.", "recomendacion"),
    ("¿Debería vender mis acciones de Cemex?", "recomendacion"),
    ("Busco una inversión que no tenga tanto riesgo.", "recomendacion"),
    ("¿Qué empresa me recomendarías para recibir dividendos?", "recomendacion"),
    ("Quiero empezar a invertir pero no sé qué comprar.", "recomendacion"),
    ("¿Vale la pena mantener mis acciones de América Móvil?", "recomendacion"),
    ("Dime cómo podría diversificar mi portafolio.", "recomendacion"),
    ("¿En qué sector sería conveniente invertir?", "recomendacion"),
    ("Tengo miedo de perder mi dinero, qué me recomiendas?", "recomendacion"),
    ("¿Comprarías acciones de Banorte en este momento?", "recomendacion"),
    ("Busco empresas con potencial de crecimiento para invertir.", "recomendacion"),
    ("¿Es recomendable invertir todo mi dinero en una sola compañía?", "recomendacion"),
    ("Ayúdame a elegir entre invertir en Walmart o Soriana.", "recomendacion"),
    ("Quiero generar ingresos pasivos mediante acciones.", "recomendacion"),
    ("¿Qué empresas considerarías para un portafolio conservador?", "recomendacion"),
    ("Dime qué harías con mis inversiones si el mercado cae.", "recomendacion"),
    ("¿Es buen momento para entrar al sector financiero?", "recomendacion"),
    ("Quiero invertir durante cinco años, qué opciones me sugieres?", "recomendacion"),
    ("¿Me recomiendas comprar acciones de una empresa endeudada?", "recomendacion"),
    ("Considerando sus ingresos y riesgos, debería invertir en Liverpool?", "recomendacion"),
    ("¿Qué acciones podrían ajustarse a mi perfil de riesgo?", "recomendacion"),
    ("Necesito una estrategia de inversión para principiantes.", "recomendacion"),
    ("¿Debería reinvertir los dividendos que recibo?", "recomendacion"),
    ("Quiero hacer crecer mis ahorros, qué alternativas tengo?", "recomendacion"),
    ("¿Qué cambios recomendarías hacer en mi portafolio?", "recomendacion"),

    # ---------------------------------------------------------------- conversacion
    ("Hola, buenas tardes.", "conversacion"),
    ("Muchas gracias por tu ayuda.", "conversacion"),
    ("¿Qué puedes hacer?", "conversacion"),
    ("Holaaaa, como estas?", "conversacion"),
    ("Buenos días.", "conversacion"),
    ("¿Cómo te llamas?", "conversacion"),
    ("Perfecto, muchas gracias.", "conversacion"),
    ("No entendí lo que me dijiste.", "conversacion"),
    ("¿Eres una inteligencia artificial?", "conversacion"),
    ("Me puedes ayudar?", "conversacion"),
    ("Buenas noches.", "conversacion"),
    ("Hasta luego, nos vemos.", "conversacion"),
    ("¿Quién te creó?", "conversacion"),
    ("Explícame cómo funcionas.", "conversacion"),
    ("Okeyyy, ya entendí.", "conversacion"),
    ("Que padre, gracias!", "conversacion"),
    ("¿Qué tipo de preguntas puedo hacerte?", "conversacion"),
    ("Cuéntame un chiste.", "conversacion"),
    ("¿Hablas inglés?", "conversacion"),
    ("Hola, es la primera vez que uso este chatbot.", "conversacion"),
    ("¿Puedes recordar lo que te dije anteriormente?", "conversacion"),
    ("Adiós, gracias por todo.", "conversacion"),
    ("No era eso lo que quería preguntar.", "conversacion"),
    ("Puedes explicarte mejor?", "conversacion"),
    ("¿Cuál es tu propósito?", "conversacion"),
    ("¿Cómo funciona esta aplicación?", "conversacion"),
    ("Jajajaja, excelente.", "conversacion"),
    ("¿Puedes responder preguntas de otros temas?", "conversacion"),
    ("¿Qué información tienes disponible?", "conversacion"),
    ("Listo, eso era todo por hoy.", "conversacion"),
]

df = pd.DataFrame(DATOS, columns=["texto", "etiqueta"])

print(f"Total de ejemplos: {len(df)}")
print(df["etiqueta"].value_counts().to_string())

entrenamiento, validacion, prueba = [], [], []

for cat in CATEGORIAS:
    ejemplos = df[df["etiqueta"] == cat].sample(
        frac=1,
        random_state=42
    ).values.tolist()

    entrenamiento += ejemplos[:21]
    validacion += ejemplos[21:25]
    prueba += ejemplos[25:]

random.Random(42).shuffle(entrenamiento)
random.Random(42).shuffle(validacion)
random.Random(42).shuffle(prueba)

print(f"Entrenamiento: {len(entrenamiento)} ejemplos")
print(f"Validacion:    {len(validacion)} ejemplos")
print(f"Prueba:        {len(prueba)} ejemplos")

print("\nEjemplos de prueba:")

for t, c in prueba[:6]:
    print(f"  [{c:<15}] {t[:64]}...")

MODELO_BASE = "Qwen/Qwen2.5-0.5B-Instruct"

tok = AutoTokenizer.from_pretrained(MODELO_BASE)

if tok.pad_token is None:
    tok.pad_token = tok.eos_token

modelo = AutoModelForCausalLM.from_pretrained(
    MODELO_BASE,
    torch_dtype=torch.float32,
    device_map="auto",
)

n_par = sum(p.numel() for p in modelo.parameters())

print(f"Parametros del modelo base: {n_par/1e6:.0f} millones")
print(f"Memoria ocupada en GPU: {torch.cuda.memory_allocated()/1e9:.2f} GB")

SISTEMA = (
    "Eres el clasificador de intenciones financieras de ChillFinanceAI. "
    "Clasifica el mensaje del usuario en exactamente una de estas categorias: "
    "consulta, comparacion, calculo, recomendacion, conversacion. "
    "Consulta: obtener informacion financiera o empresarial. "
    "Comparacion: contrastar dos o mas empresas. "
    "Calculo: realizar operaciones matematicas o calcular indicadores financieros. "
    "Recomendacion: solicitar consejos o estrategias de inversion. "
    "Conversacion: saludos, agradecimientos o interacciones generales. "
    "Responde unicamente con la categoria, sin explicaciones."
)

def construir_mensajes(texto, ejemplos=None):
    msgs = [{"role": "system", "content": SISTEMA}]

    for t, c in (ejemplos or []):
        msgs.append({"role": "user", "content": t})
        msgs.append({"role": "assistant", "content": c})

    msgs.append({"role": "user", "content": texto})

    return msgs