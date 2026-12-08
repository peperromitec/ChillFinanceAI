"""Creación de rag con de datos prueba"""
import os
import pandas as pd
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from pathlib import Path
import chromadb
from .guardrails import revisarUmbrual


#clasificador entrenado fine tuning lora 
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

#chunk y embedding 


modelo = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

if os.path.exists("datos/embeddings.npy") and os.path.exists("datos/chunks.json"):
    emb = np.load("datos/embeddings.npy")
    df = pd.read_json("datos/chunks.json")
    print("Se cargaron chunks y embeddings anteriores")

else:
    chunks = []

    carpeta = Path("datos/empresas")

    for archivo in carpeta.glob("*.md"):

        empresa = archivo.stem

        with open(archivo, "r", encoding="utf-8") as documento:
            datos = documento.read()

        partes = datos.split("##")

        for parte in partes[1:]:
            titulo, texto = parte.split("\n", 1)

            chunks.append({
                "id": len(chunks) + 1,
                "empresa": empresa,
                "titulo": titulo.strip(),
                "texto": texto.strip(),
                "categoria": "Finanzas"
            })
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

#base de datos vectorial 

empresa = chromadb.PersistentClient(path = "datos/basevec")

coleccion = empresa.get_or_create_collection(
    name = "empresas",
    configuration ={
        "hnsw": {"space": "cosine"}
    }
)

if coleccion.count () == 0:
    coleccion.add(
        ids = df["id"].astype(str).tolist(), 
        embeddings = emb.tolist(),
        documents= df["texto"].tolist(),
        metadatas =[{
            "empresa": fila["empresa"],
            "archivo": fila["empresa"]+".md",
            "titulo": fila["titulo"],
            "categoria": fila["categoria"]
            }
        for _, fila in df.iterrows()])
    print("base vectorial chromaDB")

print("Total de chunks en ChromaDB:", coleccion.count())

#rag 
def similitud_coseno(a, b):
    producto_punto = np.dot(a, b)
    norma_a = np.sqrt(np.sum(a ** 2))
    norma_b = np.sqrt(np.sum(b ** 2))
    return float(producto_punto / (norma_a * norma_b))

def buscar(consulta, k=3, empresa=None):

    v_consulta = modelo.encode(
        [consulta], normalize_embeddings=True
    )[0]

    filtro = None

    if empresa is not None:
        filtro = {"empresa": empresa}

    resultado = coleccion.query (
        query_embeddings=[v_consulta.tolist()],
        n_results=k,
        where = filtro, 
        include=["documents", "metadatas", "distances"]
    )

    filas = []

    for i, metadata in enumerate(resultado["metadatas"][0]):
        filas.append({
            "rank": i +1,
            "score": round(1 - resultado["distances"][0][i], 4),
            "id": int(resultado["ids"][0][i]),
            "empresa": metadata["empresa"],
            "archivo": metadata["archivo"],
            "titulo": metadata["titulo"],
            "categoria": metadata["categoria"],
            "texto": resultado["documents"][0][i]
        })
    return pd.DataFrame(filas)

def reportar(consulta, k=3):
    print("\n" + "═" * 78)
    print(f"CONSULTA: {consulta}")
    print("═" * 78)
    print(buscar(consulta, k).to_string(index=False))

def contextoDeChunks(consulta, k=3, empresa=None):

    resultado = buscar(consulta, k, empresa)

    if not revisarUmbrual(resultado):
        return ""

    contexto = ""

    for _, fila in resultado.iterrows():

        contexto += "Empresa: " + fila["empresa"] + "\n"
        contexto += "Archivo: " + fila["archivo"] + "\n"
        contexto += "ID del chunk: " + str(fila["id"]) + "\n"
        contexto += fila["titulo"] + "\n"
        contexto += fila["texto"] + "\n\n"

    return contexto

def detectarEmpresas(consulta):

    empresas = df["empresa"].unique()

    encontradas = []

    for empresa in empresas:

        if empresa.lower() in consulta.lower():
            encontradas.append(empresa)

    return encontradas