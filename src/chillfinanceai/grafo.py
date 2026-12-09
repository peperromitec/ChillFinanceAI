from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from .rag import clasificacionDeConsultas, contextoDeChunks, detectarEmpresas
from .generador import generar, PROVEEDOR_LLM
from .guardrails import revisarEntrada, enmascararDatos

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.memory import MemorySaver

class EstadoDeRag (TypedDict, total = False):

    messages: Annotated[list[AnyMessage], add_messages] # Memoria de mensajes del chat
    consulta:str
    proveedor:str
    k: int
    intencion:str
    contexto:str
    respuesta:str
    fuentes: list[dict]
    confianza: str
    se_abstuvo: bool

def nodoRevisarEntrada (estado:EstadoDeRag):
   """vALIDACION DE ENTRADA CON GUARDRAILS """
   consulta = estado["consulta"]
   ok, mensaje = revisarEntrada(consulta)

   if not ok:
      print ("consulta bloqueada por guardrails")
      historial = estado.get("messages", [])
      mensajeBloquedo = HumanMessage(
         content="[CONSULTA BLOQUEADA POR GUARDRAILS]",
         id = historial[-1].id  #lo quita del historial para que el prompt injection no llegue a traves del historial 
      )

      return {
         "intencion": "bloqueada",
         "respuesta": mensaje, 
         "contexto": "",
         "fuentes": [],
         "confianza": "",
         "se_abstuvo": False,
         "messages": [mensajeBloquedo, AIMessage(content= mensaje)]
      }
   return {"respuesta": ""}

def nodoClasificar(estado: EstadoDeRag):
  consulta = estado["consulta"]
  intencion = clasificacionDeConsultas(consulta)
  print("Intencion detectada:", intencion)

  return {"intencion": intencion, "respuesta": "", "fuentes": [], "confianza": "", "se_abstuvo": False}

def nodoConsulta(estado: EstadoDeRag):
    print("Entrando a consulta")

    consulta = estado["consulta"]
    k = estado["k"]

    contexto = contextoDeChunks(consulta, k)

    return {"contexto": contexto}

def nodoComparacion(estado: EstadoDeRag):
    print("Entrando a comparacion")
    consulta = estado["consulta"]
    k = estado["k"]
    empresas = detectarEmpresas(consulta)
    print("Empresas detectadas:", empresas)
    if len(empresas) < 2:
        return {
            "respuesta": "Indica al menos dos empresas para comparar."
        }
    contexto = ""
    for empresa in empresas:

        contexto += contextoDeChunks(consulta, k, empresa)
        contexto += "\n\n"
    return {"contexto": contexto}


def nodoCalculo(estado: EstadoDeRag):
    print("Entrando a calculo")
    consulta = estado["consulta"]
    k = estado["k"]
    contexto = contextoDeChunks(consulta, k)
    return {"contexto": contexto}

def nodoRecomendacion(estado: EstadoDeRag):
    print("Entrando a recomendacion")
    consulta = estado["consulta"]
    k = estado["k"]
    empresas = detectarEmpresas(consulta)
    contexto = ""
    if len(empresas) == 0:

        contexto = contextoDeChunks(consulta, k)

    else:
        for empresa in empresas:

            contexto += contextoDeChunks(consulta, k, empresa)
            contexto += "\n\n"

    return {"contexto": contexto}


def nodoConversacion(estado: EstadoDeRag):
    print("Entrando a conversacion")

    # 1. Recuperar el historial
    historial = estado.get("messages", [])

    # 2. Convertir el historial a texto
    historial_texto = "\n".join(
        f"{'Usuario' if mensaje.type == 'human' else 'Asistente'}: {mensaje.content}"
        for mensaje in historial[:-1]
    )
    print("HISTORIAL TEXTO:\n", repr(enmascararDatos(historial_texto)))
    # 3. Generar respuesta considerando el historial
    salida = generar(
        consulta=estado["consulta"],
        proveedor=estado["proveedor"],
        contexto="",
        intencion=estado["intencion"],
        historial=historial_texto,
        max_new_tokens=4096
    )
    # 4. Guardar la respuesta en el historial
    return {
        "respuesta": salida["respuesta"],
        "fuentes": salida["fuentes"], 
        "confianza": salida["confianza"],
        "se_abstuvo": salida["se_abstuvo"],
        "messages": [
            AIMessage(content=salida["respuesta"])
        ]
    }

def nodoNoReconocida(estado: EstadoDeRag):
    return {"respuesta": "¿Podrias reformular tu pregunta?"}

def nodoGenerarRespuesta(estado: EstadoDeRag):
  print("Generando respuesta")

  consulta = estado["consulta"]
  contexto = estado["contexto"]
  proveedor = estado["proveedor"]
  intencion = estado["intencion"]
  #1.Uso de guardrail umbral (aqui quitamos calculo debido a que esta ruta esta pensando en que puedas hacer calculos aunque no esten en los documentos) 
  if not contexto.strip() and intencion != "calculo":
     mensaje = (
        "No se encontro info sucifientemente relavante para responder"
     )

     return {
        "respuesta": mensaje, 
        "fuentes": [],
        "confianza": "baja",
        "se_abstuvo": True,
        "messages": [AIMessage(content = mensaje)]
     }

  # 2. Recuperar historial y formatearlo
  historial = estado.get("messages", [])
  print("Cantidad de mensajes en estado:", len(historial))

  historial_texto = "\n".join(
      f"{'Usuario' if mensaje.type == 'human' else 'Asistente'}:"
      f" {mensaje.content}"
      for mensaje in historial[:-1]
  )
  print("HISTORIAL ENVIADO:\n", repr(enmascararDatos(historial_texto)))

  # 3. Pasarlo a generar()
  salida = generar(
      consulta=consulta,
      proveedor=proveedor,
      contexto=contexto,
      intencion=intencion,
      historial=historial_texto,  # <-- Asegúrate de que esta línea esté aquí
  )

  return {"respuesta": salida["respuesta"],"fuentes": salida["fuentes"], "confianza":salida["confianza"], "se_abstuvo": salida["se_abstuvo"], "messages": [AIMessage(content=salida["respuesta"])]}

def decirditEntrada (estado: EstadoDeRag):
   if estado.get ("respuesta"):
      return "finalizar"
   return "clasificar"

def decidirRuta(estado: EstadoDeRag):
    return estado["intencion"]

def decidirComparacion(estado: EstadoDeRag):
  if estado.get("respuesta"):  # Evalúa si tiene texto no vacío
    return "finalizar"
  return "generarRespuesta"
grafo = StateGraph(EstadoDeRag)

# Creacion de nodos
grafo.add_node("revisarEntrada", nodoRevisarEntrada)
grafo.add_node("clasificar", nodoClasificar)
grafo.add_node("consulta", nodoConsulta)
grafo.add_node("comparacion", nodoComparacion)
grafo.add_node("calculo", nodoCalculo)
grafo.add_node("recomendacion", nodoRecomendacion)
grafo.add_node("conversacion", nodoConversacion)
grafo.add_node("no reconocida", nodoNoReconocida)
grafo.add_node("generarRespuesta", nodoGenerarRespuesta)

# Inicio
grafo.add_edge(START, "revisarEntrada")

grafo.add_conditional_edges(
   "revisarEntrada",
   decirditEntrada,
   {
      "finalizar": END, 
      "clasificar": "clasificar"
   }
)

# Decision de camino
grafo.add_conditional_edges(
    "clasificar",
    decidirRuta,
    {
        "consulta": "consulta",
        "comparacion": "comparacion",
        "calculo": "calculo",
        "recomendacion": "recomendacion",
        "conversacion": "conversacion",
        "no reconocida": "no reconocida"
    }
)

# Decision de comparacion
grafo.add_conditional_edges(
    "comparacion",
    decidirComparacion,
    {
        "finalizar": END,
        "generarRespuesta": "generarRespuesta"
    }
)

# Final de cada ruta
grafo.add_edge("consulta", "generarRespuesta")
grafo.add_edge("calculo", "generarRespuesta")
grafo.add_edge("generarRespuesta", END)
grafo.add_edge("recomendacion", "generarRespuesta")
grafo.add_edge("conversacion", END)
grafo.add_edge("no reconocida", END)


# Memoria 
memoria = MemorySaver()
grafoCompilado = grafo.compile(checkpointer=memoria)


if __name__ == "__main__":
  # Identificador único de la conversación
  config = {"configurable": {"thread_id": "sesion_consola_1"}}

  while True:
    consulta = input("\nPregunta: ")

    if consulta.lower() == "salir":
      break

    resultado = grafoCompilado.invoke(
        {
            "consulta": consulta,
            "proveedor": PROVEEDOR_LLM,
            "k": 3,
            "messages": [
                HumanMessage(content=consulta)
            ],  # Guarda la pregunta en memoria
        },
        config=config,  # Permite que MemorySaver recupere el historial
    )

    print("\nIntencion:", resultado["intencion"])
    print("\nRespuesta:", resultado["respuesta"])
    print("\nFuentes:", resultado["fuentes"])
    print("\nConfianza:", resultado["confianza"])
    print("\nSe abstuvo:", resultado["se_abstuvo"])
    png_bytes = grafoCompilado.get_graph().draw_mermaid_png()

    with open("grafo.png", "wb") as f:
        f.write(png_bytes)