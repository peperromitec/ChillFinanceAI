import streamlit as st
import langgraph
# 1. Cachear la carga del motor RAG para no recargar modelos en cada mensaje
import sys
from pathlib import Path
import streamlit as st

# Agrega la carpeta padre (ChillFinanceAI) a las rutas de búsqueda de Python
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

@st.cache_resource
def cargar_motor_rag():
    import src.chillfinanceai.grafo
    return src.chillfinanceai.grafo

with st.spinner("Cargando base de conocimiento..."):
    rag = cargar_motor_rag()

# 2. Selector de modelo en la barra lateral
with st.sidebar:
    st.header("Configuración")
    proveedor = st.selectbox(
        "Modelo LLM:",
        options=["gemini", "local"],
        index=0,
        help="Alterna entre la API de Gemini o Qwen en local"
    )
    k_chunks = st.slider("Fragmentos de contexto (k):", min_value=1, max_value=5, value=3)

# 3. Inicializar historial de chat
if "messages" not in st.session_state:
    st.session_state.messages = []

# 4. Mostrar mensajes anteriores
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 5. Capturar nueva pregunta y generar respuesta
if prompt := st.chat_input("Haz una consulta financiera..."):
    # Guardar y mostrar mensaje del usuario
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generar y mostrar respuesta del asistente
    with st.chat_message("assistant"):
        with st.spinner("Analizando documentos..."):
            try:
                resultado = rag.grafoCompilado.invoke({
                "consulta": prompt,
                "k": k_chunks,
                "proveedor": proveedor
            })

                respuesta = resultado["respuesta"]
            except Exception as e:
                respuesta = f"❌ Error al generar respuesta: {e}"
        
        st.markdown(respuesta)

    # Guardar respuesta del asistente en el historial
    st.session_state.messages.append({"role": "assistant", "content": respuesta})