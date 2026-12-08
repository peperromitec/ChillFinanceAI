import json
from chillfinanceai.generador import PROVEEDOR_LLM
from chillfinanceai.grafo import grafoCompilado
from langchain_core.messages import HumanMessage
from rouge_score import rouge_scorer


def ejecutar_pipeline_rag(
    pregunta: str, id_eval: int, proveedor: str = PROVEEDOR_LLM, k: int = 3
) -> dict:
  """Ejecuta el grafo de LangGraph en un hilo aislado para evaluación."""
  config = {"configurable": {"thread_id": f"eval_rouge_{id_eval}"}}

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
  }


# 1. Dataset de prueba (reemplaza con preguntas reales de tus chunks/empresas)
dataset_eval = [
    {
        "pregunta": (
            "¿Cuál fue la utilidad neta de CasitaInc en el último trimestre?"
        ),
        "referencia": (
            "La utilidad neta reportada por CasitaInc en el trimestre fue de..."
        ),
    },
    {
        "pregunta": (
            "Compara los ingresos de CasitaInc y otra empresa de tus"
            " documentos."
        ),
        "referencia": (
            "CasitaInc reportó ingresos por... mientras que la segunda"
            " empresa..."
        ),
    },
]

# 2. Inicializar scorer solo para ROUGE-1 y ROUGE-2
# Nota: en español, use_stemmer=False suele evitar recortes erróneos de palabras
# porque rouge_score usa el stemmer Porter diseñado para inglés.
scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2"], use_stemmer=False)

acumulados = {
    "rouge1": {"p": [], "r": [], "f1": []},
    "rouge2": {"p": [], "r": [], "f1": []},
}
resultados_detallados = []

print("Iniciando evaluación ROUGE-1 y ROUGE-2 de ChillFinanceAI...\n")

for i, item in enumerate(dataset_eval, start=1):
  salida = ejecutar_pipeline_rag(item["pregunta"], id_eval=i)
  candidate = salida["respuesta"]
  reference = item["referencia"]

  scores = scorer.score(reference, candidate)

  print(f"Pregunta {i} [{salida['intencion']}]")
  for metric in ["rouge1", "rouge2"]:
    s = scores[metric]
    acumulados[metric]["p"].append(s.precision)
    acumulados[metric]["r"].append(s.recall)
    acumulados[metric]["f1"].append(s.fmeasure)
    print(
        f"  {metric.upper()}: P={s.precision:.4f} | R={s.recall:.4f} |"
        f" F1={s.fmeasure:.4f}"
    )
  print()

  resultados_detallados.append({
      "id": i,
      "pregunta": item["pregunta"],
      "intencion_detectada": salida["intencion"],
      "referencia": reference,
      "respuesta_modelo": candidate,
      "rouge1": {
          "precision": round(scores["rouge1"].precision, 4),
          "recall": round(scores["rouge1"].recall, 4),
          "f1": round(scores["rouge1"].fmeasure, 4),
      },
      "rouge2": {
          "precision": round(scores["rouge2"].precision, 4),
          "recall": round(scores["rouge2"].recall, 4),
          "f1": round(scores["rouge2"].fmeasure, 4),
      },
  })

# 3. Calcular promedios globales
n = len(dataset_eval)
promedios = {
    metric: {
        "precision": round(sum(acumulados[metric]["p"]) / n, 4),
        "recall": round(sum(acumulados[metric]["r"]) / n, 4),
        "f1": round(sum(acumulados[metric]["f1"]) / n, 4),
    }
    for metric in ["rouge1", "rouge2"]
}

print("=" * 55)
for metric, vals in promedios.items():
  print(
      f"{metric.upper()} Global -> P: {vals['precision']:.4f} | R:"
      f" {vals['recall']:.4f} | F1: {vals['f1']:.4f}"
  )
print("=" * 55)

# 4. Guardar reporte en JSON
with open("reporte_rouge.json", "w", encoding="utf-8") as f:
  json.dump(
      {
          "promedios_globales": promedios,
          "detalle": resultados_detallados,
      },
      f,
      ensure_ascii=False,
      indent=2,
  )