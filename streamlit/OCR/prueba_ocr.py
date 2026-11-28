import os
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

import pymupdf
from paddleocr import PPStructureV3

# 1. Convertir la primera página del PDF a imagen PNG
doc = pymupdf.open("doc_prueba.pdf")
pagina = doc[0]
pix = pagina.get_pixmap(dpi=150)
pix.save("pagina_1.png")
doc.close()

# 2. Inicializar PaddleOCR sin oneDNN (evita el error PIR en CPU)
ocr = PPStructureV3(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    enable_mkldnn=False
)

# 3. Escanear la imagen
resultado = ocr.predict("pagina_1.png")

# 4. Extraer y guardar el texto en Markdown
texto_final = []
for bloque in resultado:
    md = bloque.markdown
    if isinstance(md, dict) and "markdown_texts" in md:
        texto_final.append(md["markdown_texts"])
    else:
        texto_final.append(str(md))

contenido = "\n\n".join(texto_final)

with open("resultado.md", "w", encoding="utf-8") as f:
    f.write(contenido)

print("Escaneo terminado. Revisa el archivo 'resultado.md'.")