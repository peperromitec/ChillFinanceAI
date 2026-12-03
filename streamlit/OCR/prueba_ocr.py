import os
from pathlib import Path

os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_in_executor"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

from io import StringIO
import pandas as pd
import pymupdf
from paddleocr import TableRecognitionPipelineV2

BASE_DIR = Path(__file__).resolve().parent
EXCEL_DIR = BASE_DIR / "excel"
EXCEL_DIR.mkdir(parents=True, exist_ok=True)

pdf_path = BASE_DIR / "doc_prueba2.pdf"
img_path = BASE_DIR / "pagina_2.png"

print("1. Convirtiendo PDF a imagen...", flush=True)
doc = pymupdf.open(pdf_path)
pix = doc[0].get_pixmap(dpi=250, colorspace=pymupdf.csGRAY)
pix.save(img_path)
doc.close()

print("2. Inicializando TableRecognitionPipelineV2...", flush=True)
pipeline = TableRecognitionPipelineV2(
    text_detection_model_name="PP-OCRv5_server_det",
    text_recognition_model_name="PP-OCRv5_server_rec",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    enable_mkldnn=False,
    cpu_threads=2
)

print("3. Extrayendo tablas...", flush=True)
resultados = pipeline.predict(str(img_path))

for res in resultados:
    tablas = res.get("table_res_list", []) if isinstance(res, dict) else res.table_res_list
    print(f"Se detectaron {len(tablas)} tabla(s).", flush=True)

    for i, tabla in enumerate(tablas, 1):
        df = pd.read_html(StringIO(tabla["pred_html"]))[0]
        print(f"\n--- Tabla {i} ---", flush=True)
        print(df.to_markdown(index=False), flush=True)

        archivo_excel = EXCEL_DIR / f"tabla_{i}.xlsx"
        df.to_excel(archivo_excel, index=False)
        print(f"Guardado: {archivo_excel}", flush=True)

print("4. Proceso finalizado con éxito.", flush=True)