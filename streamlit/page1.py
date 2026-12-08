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


# 6. Inicializar y mostrar historial visual del chat
if "messages" not in st.session_state:
  st.session_state.messages = []

for message in st.session_state.messages:
  with st.chat_message(message["role"]):
    st.markdown(message["content"])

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
      except Exception as e:
        respuesta = f"❌ Error al generar respuesta: {e}"

    st.markdown(respuesta)

  st.session_state.messages.append({"role": "assistant", "content": respuesta})