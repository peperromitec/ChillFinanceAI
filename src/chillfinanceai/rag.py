"""Creación de rag con de datos prueba"""
import os
import pandas as pd
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
from google import genai
from google.genai import types

# ==============================================================================
# 1. CONFIGURACIÓN PRINCIPAL (Alterna aquí entre "gemini" y "local")
# ==============================================================================
PROVEEDOR_LLM = "gemini"  # Opciones: "gemini" | "local"

SISTEMA = (
    "Eres ChillFinanceAI, un asistente de análisis financiero. "
    "Responde las preguntas del usuario utilizando únicamente "
    "la información proporcionada en el contexto. "
    "No inventes cifras ni información financiera. "
    "Si no encuentras información suficiente, indícalo. "
    "Responde en español de forma clara y precisa."
)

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
    MODELO_GEMINI = "gemini-2.5-flash"
    print(f"Cliente API configurado con: {MODELO_GEMINI}")

else:
    raise ValueError(f"PROVEEDOR_LLM no válido: '{PROVEEDOR_LLM}'. Usa 'gemini' o 'local'.")

# ==============================================================================
# 5. GENERACIÓN DE RESPUESTAS
# ==============================================================================
def construirPrompts(consulta, k=3):
    contexto = contextoDeChunks(consulta, k)
    return [
        {"role": "system", "content": SISTEMA},
        {
            "role": "user",
            "content": f"Contexto:\n{contexto}\nPregunta: {consulta}"
        }
    ]

@torch.no_grad()
def _generar_local(consulta, k=3, max_new_tokens=256):
    modelo_llm.eval()

    prompt = tok.apply_chat_template(
        construirPrompts(consulta, k),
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

def _generar_gemini(consulta, k=3, max_new_tokens=256):
    contexto = contextoDeChunks(consulta, k)
    mensaje_usuario = f"Contexto:\n{contexto}\nPregunta: {consulta}"

    respuesta = cliente_gemini.models.generate_content(
        model=MODELO_GEMINI,
        contents=mensaje_usuario,
        config=types.GenerateContentConfig(
            system_instruction=SISTEMA,
            temperature=0.0,
            max_output_tokens=max_new_tokens,
        )
    )
    return respuesta.text.strip()

def generar(consulta, k=3, max_new_tokens=256, proveedor=PROVEEDOR_LLM):
    if proveedor == "local":
        return _generar_local(consulta, k, max_new_tokens)
    elif proveedor == "gemini":
        return _generar_gemini(consulta, k, max_new_tokens)
    else:
        raise ValueError(f"Proveedor no soportado: {proveedor}")

# ==============================================================================
# 6. EJECUCIÓN
# ==============================================================================
if __name__ == "__main__":
    consulta = "Qué año es?"  # pon la pregunta aquí :)

    respuesta = generar(consulta)

    print(f"\n[{PROVEEDOR_LLM.upper()}] Pregunta:", consulta)
    print("\nRespuesta:", respuesta)