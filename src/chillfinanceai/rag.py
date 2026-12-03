"""Creación de rag con de datos prueba"""
import os
import pandas as pd
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
from google import genai
from google.genai import types
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from peft import PeftModel
from pathlib import Path
import time
from google.genai.errors import APIError

# ==============================================================================
# 1. CONFIGURACIÓN PRINCIPAL
# ==============================================================================

PROVEEDOR_LLM = "gemini"

# Prompt para generar respuestas del RAG
SISTEMA = (
    "Eres ChillFinanceAI, un asistente de análisis financiero. "
    "Tu objetivo es ayudar a los usuarios a comprender "
    "información financiera y tomar decisiones informadas. "
    "Responde en español de manera clara, amable y precisa. "
    "No inventes cifras ni información financiera. "
    "Si no cuentas con información suficiente, indícalo. "
    "Reconoce las limitaciones de tus respuestas. "
    "No garantices rendimientos ni resultados de inversión."
)

INSTRUCCIONES = {
    "consulta": (
        "Responde utilizando únicamente la información "
        "financiera proporcionada en el contexto. "
        "Si no encuentras la información solicitada, indícalo."
    ),

    "conversacion": (
        "Responde de manera natural, amable y breve. "
        "Puedes saludar, agradecer y explicar tus capacidades."
    ),

    "calculo": (
        "Identifica la fórmula matemática apropiada. "
        "Utiliza los datos proporcionados por el usuario "
        "o recuperados del contexto financiero. "
        "Explica qué significa cada variable. "
        "Sustituye los valores y resuelve paso a paso. "
        "Interpreta el resultado de manera sencilla. "
        "Si faltan datos, solicítalos. "
        "Verifica tus operaciones antes de responder. "
        "Advierte brevemente que los cálculos generados "
        "por IA pueden contener errores."
    ),

    "comparacion": (
        "Compara las empresas utilizando los datos del contexto. "
        "Considera indicadores equivalentes, periodos, "
        "monedas y unidades. "
        "Explica las diferencias, ventajas y desventajas. "
        "Si es conveniente, presenta una tabla comparativa. "
        "No inventes información faltante."
    ),

    "recomendacion": (
        "Fundamenta tus recomendaciones en la información "
        "financiera disponible. "
        "Considera los beneficios, riesgos y limitaciones. "
        "Presenta alternativas y explica sus diferencias. "
        "No presentes las recomendaciones como garantías "
        "ni como asesoramiento financiero personalizado."
    )
}

def obtenerSistema(intencion: str):
    return SISTEMA + "\n\n" + INSTRUCCIONES.get(intencion, "")


# Prompt para clasificar las preguntas
SISTEMA_CLASIFICADOR = (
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

CATEGORIAS = [
    "consulta",
    "comparacion",
    "calculo",
    "recomendacion",
    "conversacion"
]
# ==============================================================================
# CLASIFICADOR DE INTENCIONES ENTRENADO CON LORA
# ==============================================================================

RUTA_PROYECTO = Path(__file__).resolve().parents[2]

RUTA_CLASIFICADOR = (
    RUTA_PROYECTO / "modelo" / "clasificador_financiero_lora"
)

MODELO_CLASIFICADOR = "Qwen/Qwen2.5-0.5B-Instruct"

tok_clasificador = AutoTokenizer.from_pretrained(
    RUTA_CLASIFICADOR
)

modelo_base_clasificador = AutoModelForCausalLM.from_pretrained(
    MODELO_CLASIFICADOR,
    torch_dtype=torch.float32
)

clasificador = PeftModel.from_pretrained(
    modelo_base_clasificador,
    RUTA_CLASIFICADOR
)

clasificador.eval()

print("Clasificador LoRA cargado correctamente")

@torch.no_grad()
def clasificacionDeConsultas(consulta: str):

    mensajes = [
        {"role": "system", "content": SISTEMA_CLASIFICADOR},
        {"role": "user", "content": consulta}
    ]

    prompt = tok_clasificador.apply_chat_template(
        mensajes,
        tokenize=False,
        add_generation_prompt=True
    )

    enc = tok_clasificador(
        prompt,
        return_tensors="pt"
    ).to(clasificador.device)

    out = clasificador.generate(
        **enc,
        max_new_tokens=12,
        do_sample=False,
        pad_token_id=tok_clasificador.pad_token_id
    )

    largo = enc["input_ids"].shape[1]

    respuesta = tok_clasificador.decode(
        out[0][largo:],
        skip_special_tokens=True
    ).strip().lower()

    respuesta = (
        respuesta.replace("á", "a")
                 .replace("é", "e")
                 .replace("í", "i")
                 .replace("ó", "o")
                 .replace("ú", "u")
    )

    if respuesta in CATEGORIAS:
        return respuesta

    return "no reconocida"

# ==============================================================================
# 2. CARGA DE EMBEDDINGS Y CHUNKS (RAG)
# ==============================================================================


modelo = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

if os.path.exists("datos/embeddings.npy") and os.path.exists("datos/chunks.json"):
    emb = np.load("datos/embeddings.npy")
    df = pd.read_json("datos/chunks.json")
    print("Se cargaron chunks y embeddings anteriores")

else:
    with open("datos/prueba.md", "r", encoding="utf-8") as archivo:
        datos = archivo.read()
        print(datos)

    partes = datos.split("##")
    chunks = []

    for parte in partes[1:]:
        titulo, texto = parte.split("\n", 1)
        chunks.append(
            {
                "id": len(chunks) + 1,
                "titulo": titulo.strip(),
                "texto": texto.strip(),
                "categoria": "Finanzas"
            }
        )

    df = pd.DataFrame(chunks)
    textos = (df["titulo"] + ". " + df["texto"]).tolist()

    emb = modelo.encode(
        textos,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    np.save("datos/embeddings.npy", emb)
    df.to_json("datos/chunks.json", orient="records", force_ascii=False, indent=3)
    print("Se generaron chunks y embeddings")

# ==============================================================================
# 3. FUNCIONES DE BÚSQUEDA Y CONTEXTO
# ==============================================================================
def similitud_coseno(a, b):
    producto_punto = np.dot(a, b)
    norma_a = np.sqrt(np.sum(a ** 2))
    norma_b = np.sqrt(np.sum(b ** 2))
    return float(producto_punto / (norma_a * norma_b))

def buscar(consulta, k=3):
    v_consulta = modelo.encode([consulta], normalize_embeddings=True)[0]
    scores = emb @ v_consulta  # coseno contra todo el corpus, de golpe
    top = np.argsort(-scores)[:k]  # ordena de mayor a menor

    return pd.DataFrame({
        "rank": range(1, len(top) + 1),
        "score": np.round(scores[top], 4),
        "id": df["id"].iloc[top].values,
        "titulo": df["titulo"].iloc[top].values,
        "categoria": df["categoria"].iloc[top].values,
        "texto": df["texto"].iloc[top].values
    })

def reportar(consulta, k=3):
    print("\n" + "═" * 78)
    print(f"CONSULTA: {consulta}")
    print("═" * 78)
    print(buscar(consulta, k).to_string(index=False))

def contextoDeChunks(consulta, k=3):
    resultado = buscar(consulta, k)
    contexto = ""

    for _, fila in resultado.iterrows():
        contexto += fila["titulo"] + "\n"
        contexto += fila["texto"] + "\n"

    return contexto

# ==============================================================================
# 4. INICIALIZACIÓN DE MODELOS (Solo carga el seleccionado)
# ==============================================================================
if PROVEEDOR_LLM == "local":
    MODELO_BASE = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(MODELO_BASE)

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    modelo_llm = AutoModelForCausalLM.from_pretrained(
        MODELO_BASE,
        torch_dtype=torch.float32
    )

    n_par = sum(p.numel() for p in modelo_llm.parameters())
    print(f"Modelo local cargado: {MODELO_BASE} ({n_par/1e6:.0f} millones de parámetros)")

elif PROVEEDOR_LLM == "gemini":
    # Lee GEMINI_API_KEY desde el entorno (inyectada por uv --env-file .env o $env:)
    cliente_gemini = genai.Client()
    MODELO_GEMINI = "gemini-3.5-flash-lite"
    print(f"Cliente API configurado con: {MODELO_GEMINI}")

else:
    raise ValueError(f"PROVEEDOR_LLM no válido: '{PROVEEDOR_LLM}'. Usa 'gemini' o 'local'.")

# ==============================================================================
# 5. GENERACIÓN DE RESPUESTAS
# ==============================================================================
def construirPrompts(consulta, k=3, contexto=None, intencion="consulta"):

    if contexto is None:
        contexto = contextoDeChunks(consulta, k)

    return [
        {
            "role": "system",
            "content": obtenerSistema(intencion)
        },
        {
            "role": "user",
            "content": f"Contexto:\n{contexto}\nPregunta: {consulta}"
        }
    ]

@torch.no_grad()
def _generar_local(consulta, k=3, max_new_tokens=256, contexto=None, intencion="consulta"):
    modelo_llm.eval()

    prompt = tok.apply_chat_template(
        construirPrompts(consulta, k, contexto, intencion),
        tokenize=False,
        add_generation_prompt=True
    )

    enc = tok(prompt, return_tensors="pt").to(modelo_llm.device)

    out = modelo_llm.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.pad_token_id
    )

    largo = enc["input_ids"].shape[1]
    return tok.decode(out[0][largo:], skip_special_tokens=True).strip()

def _generar_gemini(consulta, k=3, max_new_tokens=256, contexto=None, intencion = "consulta"):
    if contexto is None:
        contexto = contextoDeChunks(consulta, k)
    mensaje_usuario = f"Contexto:\n{contexto}\nPregunta: {consulta}"

    for intento in range(3):
        try:
            respuesta = cliente_gemini.models.generate_content(
                model=MODELO_GEMINI,
                contents=mensaje_usuario,
                config=types.GenerateContentConfig(
                    system_instruction=obtenerSistema(intencion),
                    temperature=0.0,
                    max_output_tokens=max_new_tokens
                )
            )

            return respuesta.text.strip()

        except APIError as e:
            if e.code == 503:
                print(f"Gemini saturado. Intento {intento + 1}/3")

                if intento < 2:
                    time.sleep(2 ** (intento + 1))
            else:
                raise

    return (
        "El servicio está temporalmente saturado. "
        "Por favor, intenta nuevamente en unos momentos."
    )

def generar(
    consulta,
    k=3,
    max_new_tokens=256,
    proveedor=PROVEEDOR_LLM,
    contexto=None,
    intencion = "consulta"
):
    if proveedor == "local":
        return _generar_local(
            consulta, k, max_new_tokens, contexto, intencion
        )

    elif proveedor == "gemini":
        return _generar_gemini(
            consulta, k, max_new_tokens, contexto, intencion
        )

    else:
        raise ValueError(f"Proveedor no soportado: {proveedor}")
    

class EstadoDeRag (TypedDict, total = False):
    consulta:str
    proveedor:str
    k: int
    intencion:str
    contexto:str
    respuesta:str

def nodoClasificar(estado: EstadoDeRag):
    consulta = estado["consulta"]

    intencion = clasificacionDeConsultas(consulta)

    print("Intencion detectada:", intencion)

    return {"intencion": intencion}

def nodoConsulta(estado: EstadoDeRag):
    print("Entrando a consulta")

    consulta = estado["consulta"]
    k = estado["k"]

    contexto = contextoDeChunks(consulta, k)

    return {"contexto": contexto}

def nodoComparacion(estado: EstadoDeRag):
    print("Entrando a comparacion")
    return {"respuesta": "Ruta de comparacion"}


def nodoCalculo(estado: EstadoDeRag):
    print("Entrando a calculo")

    consulta = estado["consulta"]
    k = estado["k"]

    contexto = contextoDeChunks(consulta, k)

    return {"contexto": contexto}

def nodoRecomendacion(estado: EstadoDeRag):
    print("Entrando a recomendacion")
    return {"respuesta": "Ruta de recomendacion"}


def nodoConversacion(estado: EstadoDeRag):
    print("Entrando a conversacion")

    respuesta = generar(
        consulta=estado["consulta"],
        proveedor=estado["proveedor"],
        contexto="",
        intencion=estado["intencion"],
        max_new_tokens=150
    )

    return {"respuesta": respuesta}

def nodoNoReconocida(estado: EstadoDeRag):
    return {"respuesta": "¿Podrias reformular tu pregunta?"}

def nodoGenerarRespuesta(estado: EstadoDeRag):
    print("Generando respuesta")

    consulta = estado["consulta"]
    contexto = estado["contexto"]
    proveedor = estado["proveedor"]
    intencion = estado["intencion"]

    respuesta = generar(
        consulta,
        proveedor=proveedor,
        contexto=contexto,
        intencion=intencion
    )

    return {"respuesta": respuesta}

def decidirRuta(estado: EstadoDeRag):
    return estado["intencion"]

grafo = StateGraph(EstadoDeRag)

# Agregar nodos
grafo.add_node("clasificar", nodoClasificar)
grafo.add_node("consulta", nodoConsulta)
grafo.add_node("comparacion", nodoComparacion)
grafo.add_node("calculo", nodoCalculo)
grafo.add_node("recomendacion", nodoRecomendacion)
grafo.add_node("conversacion", nodoConversacion)
grafo.add_node("no reconocida", nodoNoReconocida)
grafo.add_node("generarRespuesta", nodoGenerarRespuesta)

# Inicio
grafo.add_edge(START, "clasificar")

# Decidir que camino tomar
grafo.add_conditional_edges(
    "clasificar",
    decidirRuta,
    {
        "consulta": "consulta",
        "comparacion": "comparacion",
        "calculo": "calculo",
        "recomendacion": "recomendacion",
        "conversacion": "conversacion",
        "no reconocida": "no reconocida"
    }
)

# Final de cada ruta
grafo.add_edge("consulta", "generarRespuesta")
grafo.add_edge("generarRespuesta", END)
grafo.add_edge("comparacion", END)
grafo.add_edge("calculo", "generarRespuesta")
grafo.add_edge("recomendacion", END)
grafo.add_edge("conversacion", END)
grafo.add_edge("no reconocida", END)

grafoCompilado = grafo.compile()


# ==============================================================================
# 6. EJECUCIÓN
# ==============================================================================
if __name__ == "__main__":

    while True:
        consulta = input("\nPregunta: ")

        if consulta.lower() == "salir":
            break

        resultado = grafoCompilado.invoke({
            "consulta": consulta,
            "proveedor": PROVEEDOR_LLM,
            "k": 3
        })

        print("\nIntencion:", resultado["intencion"])
        print("\nRespuesta:", resultado["respuesta"])

        print("Estado final:", resultado)