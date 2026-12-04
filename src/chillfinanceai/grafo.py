
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from .rag import clasificacionDeConsultas, contextoDeChunks
from .generador import generar, PROVEEDOR_LLM

  
#caminos que se desarollaron en langgraph 
class EstadoDeRag (TypedDict, total = False):
    consulta:str
    proveedor:str
    k: int
    intencion:str
    contexto:str
    respuesta:str

def nodoClasificar(estado: EstadoDeRag):
    consulta = estado["consulta"]

    intencion = clasificacionDeConsultas(consulta)

    print("Intencion detectada:", intencion)

    return {"intencion": intencion}

def nodoConsulta(estado: EstadoDeRag):
    print("Entrando a consulta")

    consulta = estado["consulta"]
    k = estado["k"]

    contexto = contextoDeChunks(consulta, k)

    return {"contexto": contexto}

def nodoComparacion(estado: EstadoDeRag):
    print("Entrando a comparacion")
    return {"respuesta": "Ruta de comparacion"}


def nodoCalculo(estado: EstadoDeRag):
    print("Entrando a calculo")

    consulta = estado["consulta"]
    k = estado["k"]

    contexto = contextoDeChunks(consulta, k)

    return {"contexto": contexto}

def nodoRecomendacion(estado: EstadoDeRag):
    print("Entrando a recomendacion")
    return {"respuesta": "Ruta de recomendacion"}


def nodoConversacion(estado: EstadoDeRag):
    print("Entrando a conversacion")

    respuesta = generar(
        consulta=estado["consulta"],
        proveedor=estado["proveedor"],
        contexto="",
        intencion=estado["intencion"],
        max_new_tokens=150
    )

    return {"respuesta": respuesta}

def nodoNoReconocida(estado: EstadoDeRag):
    return {"respuesta": "¿Podrias reformular tu pregunta?"}

def nodoGenerarRespuesta(estado: EstadoDeRag):
    print("Generando respuesta")

    consulta = estado["consulta"]
    contexto = estado["contexto"]
    proveedor = estado["proveedor"]
    intencion = estado["intencion"]

    respuesta = generar(
        consulta,
        proveedor=proveedor,
        contexto=contexto,
        intencion=intencion
    )

    return {"respuesta": respuesta}

def decidirRuta(estado: EstadoDeRag):
    return estado["intencion"]

grafo = StateGraph(EstadoDeRag)


grafo.add_node("clasificar", nodoClasificar)
grafo.add_node("consulta", nodoConsulta)
grafo.add_node("comparacion", nodoComparacion)
grafo.add_node("calculo", nodoCalculo)
grafo.add_node("recomendacion", nodoRecomendacion)
grafo.add_node("conversacion", nodoConversacion)
grafo.add_node("no reconocida", nodoNoReconocida)
grafo.add_node("generarRespuesta", nodoGenerarRespuesta)

# Inicio
grafo.add_edge(START, "clasificar")

#decision de camino 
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

# Final de cada ruta
grafo.add_edge("consulta", "generarRespuesta")
grafo.add_edge("generarRespuesta", END)
grafo.add_edge("comparacion", END)
grafo.add_edge("calculo", "generarRespuesta")
grafo.add_edge("recomendacion", END)
grafo.add_edge("conversacion", END)
grafo.add_edge("no reconocida", END)

grafoCompilado = grafo.compile()



if __name__ == "__main__":

    while True:
        consulta = input("\nPregunta: ")

        if consulta.lower() == "salir":
            break

        resultado = grafoCompilado.invoke({
            "consulta": consulta,
            "proveedor": PROVEEDOR_LLM,
            "k": 3
        })

        print("\nIntencion:", resultado["intencion"])
        print("\nRespuesta:", resultado["respuesta"])

        print("Estado final:", resultado)