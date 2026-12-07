# Este archivo nos sirve para descargar de hugging face un subconjunto de noticias financieras de aproximadamente 1 MB, para poder hacer pruebas sin descargar todo el dataset completo.
import json
from pathlib import Path
from datasets import load_dataset

LIMITE_BYTES = 1 * 1024 * 1024  # 1 MB exacto (1,048,576 bytes)
SALIDA = Path("datos/noticias_1mb.json")
SALIDA.parent.mkdir(parents=True, exist_ok=True)

# 1. Abrir en modo streaming (no descarga los archivos completos)
ds = load_dataset(
    "Brianferrell787/financial-news-multisource",
    split="train",
    streaming=True
)

chunks = []
bytes_acumulados = 0

for i, fila in enumerate(ds, start=1):
    texto = (fila.get("text") or "").strip()
    if not texto:
        continue

    fecha = str(fila.get("date") or "Sin fecha")
    extras = fila.get("extra_fields") or {}
    fuente = extras.get("dataset", "Financial News") if isinstance(extras, dict) else "Financial News"

    registro = {
        "id": i,
        "titulo": f"{fuente} ({fecha[:10]})",
        "texto": texto,
        "categoria": "Noticias Financieras"
    }

    # Medir cuánto ocupa este registro en JSON (UTF-8)
    tamano_registro = len(json.dumps(registro, ensure_ascii=False).encode("utf-8"))

    if bytes_acumulados + tamano_registro > LIMITE_BYTES:
        break

    chunks.append(registro)
    bytes_acumulados += tamano_registro

# 2. Guardar el subconjunto de ~1 MB
with open(SALIDA, "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)

print(f"Listo: {len(chunks)} noticias guardadas en '{SALIDA}' ({bytes_acumulados / 1024:.2f} KB).") 
