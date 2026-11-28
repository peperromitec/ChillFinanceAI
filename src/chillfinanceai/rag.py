"""Creación de rag con de datos prueba"""
import pandas as pd
import numpy as np 
from sentence_transformers import SentenceTransformer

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
print(df)

"""pasamos en el embeddings"""
modelo = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" 
)

textos = (df["titulo"] + ". " + df["texto"]).tolist()

emb = modelo.encode(
    textos,
    normalize_embeddings=True,
    show_progress_bar=True,
)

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
