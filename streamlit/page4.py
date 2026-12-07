
import streamlit as st
# 1. Cachear la carga del motor RAG para no recargar modelos en cada mensaje
import sys
import uuid
from chillfinanceai.grafo import grafoCompilado
from streamlit_agraph import Config, Edge, Node, agraph
import streamlit as st

st.title("Metrics Page📄")

st.subheader("Grafo de conocimiento")

@st.cache_data
def generar_grafo_mermaid(_grafo):
  return _grafo.get_graph().draw_mermaid_png()

imagen_png = generar_grafo_mermaid(grafoCompilado)
st.image(
      imagen_png,
      caption="Grafo de estados compilado",
      use_container_width=True,
  )

estructura = grafoCompilado.get_graph()

# Convertir nodos de LangGraph a nodos interactivos
nodos = []
for node_id in estructura.nodes:
    color = "#FF4B4B" if node_id in ["__start__", "__end__"] else "#1F77B4"
    nodos.append(Node(id=node_id, label=node_id, size=25, color=color))

# Convertir conexiones (edges) de LangGraph
aristas = []
for edge in estructura.edges:
    aristas.append(Edge(
        source=edge.source,
        target=edge.target,
        type="CURVE_SMOOTH",
        label="condicional" if edge.conditional else ""
    ))

# Configuración de física y controles
config = Config(
    width=800,
    height=500,
    directed=True,
    physics=True,
    hierarchical=True
)

# Renderizar y capturar si el usuario hace clic en algún nodo
nodo_seleccionado = agraph(nodes=nodos, edges=aristas, config=config)

if nodo_seleccionado:
    st.info(f"Nodo seleccionado: **{nodo_seleccionado}**")