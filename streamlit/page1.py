from pathlib import Path
import sys
import uuid
from langchain_core.messages import HumanMessage
import streamlit as st
from streamlit_agraph import Config, Edge, Node, agraph

# 1. Configurar rutas de Python antes de importar el paquete
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
  sys.path.append(str(ROOT_DIR))


# 2. Cachear la carga del motor RAG (una sola vez en toda la sesión del servidor)
@st.cache_resource
def cargar_motor_rag():
  from chillfinanceai.grafo import grafoCompilado

  return grafoCompilado


with st.spinner("Cargando base de conocimiento y modelos..."):
  grafoCompilado = cargar_motor_rag()

# 3. Inicializar ID único de conversación para la memoria de LangGraph
if "thread_id" not in st.session_state:
  st.session_state.thread_id = str(uuid.uuid4())

# 4. Barra lateral con configuración y botón para reiniciar memoria
with st.sidebar:
  st.header("Configuración")
  proveedor = st.selectbox(
      "Modelo LLM:",
      options=["gemini", "local"],
      index=0,
      help="Alterna entre la API de Gemini o Qwen en local",
  )
  k_chunks = st.slider(
      "Fragmentos de contexto (k):", min_value=1, max_value=5, value=3
  )

  if st.button("🗑️ Nueva conversación"):
    st.session_state.messages = []
    st.session_state.thread_id = str(uuid.uuid4())
    st.rerun()

# 5. Sección de Visualización del Grafo (una sola vez, organizada en pestañas)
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

st.divider()

def mostrarFuentes (fuentes, confianza, se_abstuvo):
  if confianza:
    st.caption(f"Confianza del modelo: {confianza}")
  if se_abstuvo:
    st.warning("No se encontró info suficiente")
  if fuentes: 
    with st.expander(f"Fuentes consultadas ({len(fuentes)})"):
      for fuente in fuentes:
        st.markdown(f"{fuente["archivo"]}")
        st.write(f"Sección: {fuente["seccion"]}")
        st.caption(f"ID del chunk:{fuente["id_chunk"]}")
# 6. Inicializar y mostrar historial visual del chat
if "messages" not in st.session_state:
  st.session_state.messages = []

for message in st.session_state.messages:
  with st.chat_message(message["role"]):
    st.markdown(message["content"])

    if message["role"] == "assistant":
      mostrarFuentes(
        message.get("fuentes", []),
        message.get("confianza", ""), 
        message.get("se_abstuvo", False)
      )

# 7. Capturar nueva pregunta y ejecutar el grafo con memoria
if prompt := st.chat_input("Haz una consulta financiera..."):
  st.session_state.messages.append({"role": "user", "content": prompt})
  with st.chat_message("user"):
    st.markdown(prompt)

  with st.chat_message("assistant"):
    with st.spinner("Analizando documentos..."):
      try:
        config_sesion = {
            "configurable": {"thread_id": st.session_state.thread_id}
        }

        resultado = grafoCompilado.invoke(
            {
                "consulta": prompt,
                "k": k_chunks,
                "proveedor": proveedor,
                "messages": [HumanMessage(content=prompt)],
            },
            config=config_sesion,
        )

        respuesta = resultado["respuesta"]
        fuentes = resultado["fuentes"]
        confianza = resultado["confianza"]
        se_abstuvo = resultado["se_abstuvo"]
      except Exception as e:
        respuesta = f"❌ Error al generar respuesta: {e}"
        fuentes = []
        confianza = ""
        se_abstuvo = False

    st.markdown(respuesta)

    mostrarFuentes(fuentes, confianza, se_abstuvo)

  st.session_state.messages.append({"role": "assistant", "content": respuesta, "fuentes": fuentes, "confianza": confianza, "se_abstuvo": se_abstuvo})