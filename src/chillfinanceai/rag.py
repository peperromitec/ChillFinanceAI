"""Creación de rag con de datos prueba"""
import pandas as pd
import os
import numpy as np 
from sentence_transformers import SentenceTransformer
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


modelo = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" 
)

"""Si ya los tienes cargados ooo para hacer los chunks o embeddings"""
if os.path.exists("datos/embeddings.npy") and os.path.exists("datos/chunks.json"):
    emb = np.load("datos/embeddings.npy")
    df = pd.read_json("datos/chunks.json")

    print("Se cargaron chunks y embeddings anteriores ")

else: 
    with open("datos/prueba.md", "r", encoding="utf-8") as archivo:
        datos = archivo.read()
        print(datos)

    """Divición en chunks"""
    partes =datos.split("##")

    chunks = []
    
    for parte in partes [1:]:
        titulo, texto = parte.split("\n", 1)

        chunks.append(
        {
            "id": len(chunks) + 1,
            "titulo": titulo.strip(),
            "texto": texto.strip(),
            "categoria": "Finanzas"
        }
        )
        
    df =pd.DataFrame(chunks)
    textos = (df["titulo"] + ". " + df["texto"]).tolist()

    emb = modelo.encode(
        textos,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    """poner los embs en los archivos """
    np.save("datos/embeddings.npy", emb)

    df.to_json("datos/chunks.json", orient = "records", force_ascii=False, indent = 3)

    print("Se generaron chunks y embeddings")

def similitud_coseno(a, b):
    producto_punto = np.dot(a, b)
    norma_a = np.sqrt(np.sum(a ** 2))
    norma_b = np.sqrt(np.sum(b ** 2))
    return float(producto_punto / (norma_a * norma_b))

def buscar(consulta, k=3):
    v_consulta = modelo.encode([consulta], normalize_embeddings=True)[0]

    scores = emb @ v_consulta # coseno contra todo el corpus, de golpe

    top = np.argsort(-scores)[:k] # el signo negativo ordena de mayor a menor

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

def contextoDeChunks (consulta, k=3):
    resultado = buscar(consulta, k)

    contexto = ""

    for _, fila in resultado.iterrows():
        contexto += fila["titulo"] + "\n"
        contexto += fila["texto"] + "\n"
    
    return contexto

MODELO_BASE = "Qwen/Qwen2.5-0.5B-Instruct"

tok = AutoTokenizer.from_pretrained(MODELO_BASE)

if tok.pad_token is None:
    tok.pad_token = tok.eos_token

modelo_llm = AutoModelForCausalLM.from_pretrained(
    MODELO_BASE,
    torch_dtype=torch.float32
)

n_par = sum(p.numel() for p in modelo_llm.parameters())

print(f"Parámetros del modelo base: {n_par/1e6:.0f} millones")

SISTEMA = (
    "Eres ChillFinanceAI, un asistente de análisis financiero. "
    "Responde las preguntas del usuario utilizando únicamente "
    "la información proporcionada en el contexto. "
    "No inventes cifras ni información financiera. "
    "Si no encuentras información suficiente, indícalo. "
    "Responde en español de forma clara y precisa."
)

def construirPrompts(consulta, k=3):

    contexto = contextoDeChunks(consulta, k)

    prompts = [
        {"role": "system", "content": SISTEMA},
        {
            "role": "user",
            "content": f"Contexto:\n{contexto}\nPregunta: {consulta}"
        }
    ]

    return prompts

@torch.no_grad()
def generar(consulta, k=3, max_new_tokens=256):

    modelo_llm.eval()

    prompt = tok.apply_chat_template(
        construirPrompts(consulta, k),
        tokenize=False,
        add_generation_prompt=True
    )

    enc = tok(
        prompt,
        return_tensors="pt"
    ).to(modelo_llm.device)

    out = modelo_llm.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.pad_token_id
    )

    largo = enc["input_ids"].shape[1]

    respuesta = tok.decode(
        out[0][largo:],
        skip_special_tokens=True
    ).strip()

    return respuesta

if __name__ == "__main__":

    consulta = "" #pon la pregunta aqui :)

    respuesta = generar(consulta)

    print("\nPregunta:", consulta)
    print("\nRespuesta:", respuesta)