import json
import re
from chillfinanceai.generador import PROVEEDOR_LLM
from chillfinanceai.grafo import grafoCompilado
from langchain_core.messages import HumanMessage
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu, sentence_bleu
from rouge_score import rouge_scorer


def tokenizar(texto: str) -> list[str]:
  # Convierte a minúsculas y extrae palabras/números ignorando signos de puntuación
  return re.findall(r"\w+", texto.lower())


def ejecutar_pipeline_rag(
    pregunta: str, id_eval: int, proveedor: str = PROVEEDOR_LLM, k: int = 3
) -> dict:
  """Ejecuta el grafo de LangGraph en un hilo aislado para evaluación."""
  config = {"configurable": {"thread_id": f"eval_benchmark_{id_eval}"}}

  estado_final = grafoCompilado.invoke(
      {
          "consulta": pregunta,
          "proveedor": proveedor,
          "k": k,
          "messages": [HumanMessage(content=pregunta)],
      },
      config=config,
  )

  return {
      "respuesta": estado_final.get("respuesta", ""),
      "intencion": estado_final.get("intencion", ""),
      "contexto": estado_final.get("contexto", ""),
  }


# 1. Dataset de prueba (Ground Truth con preguntas reales de tus documentos)
dataset_eval = [
    {
        "pregunta": (
            "¿Cuál fue la utilidad neta reportada en el último trimestre?"
        ),
        "referencia": (
            "La utilidad neta del trimestre fue de 1,250 millones de pesos, un"
            " incremento del 8% anual."
        ),
    },
    {
        "pregunta": (
            "¿Qué subsidiarias tienen mayor exposición a deuda en dólares?"
        ),
        "referencia": (
            "Las subsidiarias en Norteamérica y Europa concentran el 70% de la"
            " deuda denominada en dólares."
        ),
    },
]

smoothing = SmoothingFunction().method1
scorer_rouge = rouge_scorer.RougeScorer(
    ["rouge1", "rouge2", "rougeL"], use_stemmer=False
)

referencias_corpus = []
candidatos_corpus = []
scores_rouge_l = []
resultados_detallados = []

print("Iniciando evaluación de ChillFinanceAI...\n")

for i, item in enumerate(dataset_eval, start=1):
  # 2. Llamada real a tu grafo de LangGraph
  salida = ejecutar_pipeline_rag(item["pregunta"], id_eval=i)
  respuesta_modelo = salida["respuesta"]

  # 3. Tokenización para BLEU
  ref_tokens = [tokenizar(item["referencia"])]
  cand_tokens = tokenizar(respuesta_modelo)

  referencias_corpus.append(ref_tokens)
  candidatos_corpus.append(cand_tokens)

  # Métricas individuales por pregunta
  bleu_ind = sentence_bleu(
      ref_tokens, cand_tokens, smoothing_function=smoothing
  )
  rouge_ind = scorer_rouge.score(item["referencia"], respuesta_modelo)[
      "rougeL"
  ].fmeasure
  scores_rouge_l.append(rouge_ind)

  print(f"Pregunta {i} [{salida['intencion']}]")
  print(f"  BLEU-4:  {bleu_ind:.4f} | ROUGE-L: {rouge_ind:.4f}")
  print(f"  Modelo:  {respuesta_modelo[:100]}...\n")

  resultados_detallados.append({
      "id": i,
      "pregunta": item["pregunta"],
      "intencion_detectada": salida["intencion"],
      "referencia": item["referencia"],
      "respuesta_modelo": respuesta_modelo,
      "bleu_4": round(bleu_ind, 4),
      "rouge_l": round(rouge_ind, 4),
  })

# 4. Scores globales de todo el sistema
bleu_global = corpus_bleu(
    referencias_corpus, candidatos_corpus, smoothing_function=smoothing
)
rouge_l_global = sum(scores_rouge_l) / len(scores_rouge_l)

print("=" * 45)
print(f"BLEU-4 Global del sistema:  {bleu_global:.4f}")
print(f"ROUGE-L Promedio (F1):      {rouge_l_global:.4f}")
print("=" * 45)

# 5. Exportar reporte para tu documentación o visualización en Streamlit
with open("reporte_metricas.json", "w", encoding="utf-8") as f:
  json.dump(
      {
          "bleu_4_global": round(bleu_global, 4),
          "rouge_l_global": round(rouge_l_global, 4),
          "detalle": resultados_detallados,
      },
      f,
      ensure_ascii=False,
      indent=2,
  )