
import streamlit as st
# 1. Cachear la carga del motor RAG para no recargar modelos en cada mensaje
import sys
import json
import uuid
from chillfinanceai.grafo import grafoCompilado
from streamlit_agraph import Config, Edge, Node, agraph
import streamlit as st
import re
import pandas as pd
from nltk.translate.bleu_score import corpus_bleu, sentence_bleu, SmoothingFunction
from pathlib import Path
from langchain_core.messages import HumanMessage
from rouge_score import rouge_scorer


st.title("Metrics Page📄")

st.subheader("Grafo de conocimiento")

tab_interactivo, tab_estatico = st.tabs(
    ["🕸️ Grafo Interactivo", "🖼️ Diagrama Mermaid"]
)

with tab_interactivo:
  estructura = grafoCompilado.get_graph()

  nodos = [
      Node(
          id=node_id,
          label=node_id,
          size=25,
          color="#FF4B4B" if node_id in ["__start__", "__end__"] else "#1F77B4",
      )
      for node_id in estructura.nodes
  ]

  aristas = [
      Edge(
          source=edge.source,
          target=edge.target,
          type="CURVE_SMOOTH",
          label="condicional" if edge.conditional else "",
      )
      for edge in estructura.edges
  ]

  config_grafo = Config(
      width=800, height=450, directed=True, physics=True, hierarchical=True
  )

  nodo_seleccionado = agraph(nodes=nodos, edges=aristas, config=config_grafo)
  if nodo_seleccionado:
    st.info(f"Nodo seleccionado: **{nodo_seleccionado}**")

with tab_estatico:

  @st.cache_data
  def generar_grafo_mermaid(_grafo):
    return _grafo.get_graph().draw_mermaid_png()

  st.image(
      generar_grafo_mermaid(grafoCompilado),
      caption="Grafo de estados compilado",
      use_container_width=True,
  )
#=========================================================================================================================
# METRICAS
#=========================================================================================================================
st.divider()
st.subheader("Métricas de Evaluación Automáticas")


try:
  with open("reporte_metricas.json", "r", encoding="utf-8") as f:
    reporte = json.load(f)

  col1, col2 = st.columns(2)
  col1.metric("BLEU-4 Global", f"{reporte['bleu_4_global']:.4f}")
  col2.metric("ROUGE-L Promedio", f"{reporte['rouge_l_global']:.4f}")

  df_eval = pd.DataFrame(reporte["detalle"])
  st.dataframe(df_eval, use_container_width=True)
except FileNotFoundError:
  st.info("Ejecuta `uv run python evaluacion.py` para generar las métricas.")
st.info(
    "Estas métricas se generan automáticamente al ejecutar el script de evaluación, comparando las respuestas del modelo con las referencias humanas en el dataset de evaluación.")

st.header("📊 Evaluación del RAG: ROUGE-1 y ROUGE-2")

tab_reporte, tab_vivo = st.tabs(
    ["📁 Reporte del Dataset (JSON)", "⚡ Prueba en Vivo"]
)

# --- PESTAÑA 1: Leer reporte_rouge.json generado por evaluacionRouge.py ---
with tab_reporte:
  ruta_reporte = Path("reporte_rouge.json")

  if ruta_reporte.exists():
    with open(ruta_reporte, "r", encoding="utf-8") as f:
      reporte = json.load(f)

    prom = reporte["promedios_globales"]

    col1, col2 = st.columns(2)
    with col1:
      st.subheader("ROUGE-1 (Unigramas)")
      st.metric("F1-Score", f"{prom['rouge1']['f1']:.4f}")
      st.caption(
          f"Precision: {prom['rouge1']['precision']:.4f} | Recall:"
          f" {prom['rouge1']['recall']:.4f}"
      )

    with col2:
      st.subheader("ROUGE-2 (Bigramas)")
      st.metric("F1-Score", f"{prom['rouge2']['f1']:.4f}")
      st.caption(
          f"Precision: {prom['rouge2']['precision']:.4f} | Recall:"
          f" {prom['rouge2']['recall']:.4f}"
      )

    st.divider()

    # Tabla detallada por pregunta
    filas = []
    for item in reporte["detalle"]:
      filas.append({
          "ID": item["id"],
          "Intención": item["intencion_detectada"],
          "Pregunta": item["pregunta"],
          "ROUGE-1 (F1)": item["rouge1"]["f1"],
          "ROUGE-1 (P / R)": (
              f"{item['rouge1']['precision']:.3f} /"
              f" {item['rouge1']['recall']:.3f}"
          ),
          "ROUGE-2 (F1)": item["rouge2"]["f1"],
          "ROUGE-2 (P / R)": (
              f"{item['rouge2']['precision']:.3f} /"
              f" {item['rouge2']['recall']:.3f}"
          ),
          "Respuesta Modelo": item["respuesta_modelo"],
      })

    st.dataframe(pd.DataFrame(filas), use_container_width=True)
  else:
    st.warning(
        "Aún no existe `reporte_rouge.json`. Ejecuta `uv run python"
        " evaluacionRouge.py` primero."
    )

# --- PESTAÑA 2: Evaluar una pregunta vs referencia en tiempo real ---
with tab_vivo:
  pregunta_eval = st.text_input(
      "Pregunta financiera:",
      placeholder="Ej. ¿Cuál fue la utilidad neta de CasitaInc?",
  )
  referencia_eval = st.text_area(
      "Respuesta esperada (Ground Truth):",
      placeholder="Escribe aquí la respuesta de referencia...",
  )

  if st.button("Calcular ROUGE-1 y ROUGE-2"):
    if pregunta_eval and referencia_eval:
      with st.spinner("Consultando grafo y calculando métricas..."):
        salida = grafoCompilado.invoke(
            {
                "consulta": pregunta_eval,
                "k": 3,
                "proveedor": "gemini",
                "messages": [HumanMessage(content=pregunta_eval)],
            },
            config={"configurable": {"thread_id": "eval_streamlit_vivo"}},
        )
        respuesta_modelo = salida.get("respuesta", "")

        scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2"], use_stemmer=False
        )
        scores = scorer.score(referencia_eval, respuesta_modelo)

      st.markdown("**Respuesta generada por ChillFinanceAI:**")
      st.info(respuesta_modelo)

      c1, c2 = st.columns(2)
      with c1:
        st.metric("ROUGE-1 F1", f"{scores['rouge1'].fmeasure:.4f}")
        st.write(
            f"Precision: `{scores['rouge1'].precision:.4f}` | Recall:"
            f" `{scores['rouge1'].recall:.4f}`"
        )
      with c2:
        st.metric("ROUGE-2 F1", f"{scores['rouge2'].fmeasure:.4f}")
        st.write(
            f"Precision: `{scores['rouge2'].precision:.4f}` | Recall:"
            f" `{scores['rouge2'].recall:.4f}`"
        )
    else:
      st.error("Ingresa tanto la pregunta como la respuesta esperada.")