from datetime import datetime
import json
from pathlib import Path
import sys
import uuid
from langchain_core.messages import HumanMessage
import pandas as pd
import streamlit as st

# 1. Configurar rutas de Python antes de importar el paquete
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# Carpeta donde se guardarán los historiales CSV
HISTORIAL_DIR = ROOT_DIR / "datos" / "conversaciones"
HISTORIAL_DIR.mkdir(parents=True, exist_ok=True)

st.header("💬 Chat financiero")

# 2. Cachear la carga del motor RAG (una sola vez en toda la sesión del servidor)
@st.cache_resource
def cargar_motor_rag():
    from chillfinanceai.grafo import grafoCompilado
    return grafoCompilado

with st.spinner("Cargando base de conocimiento y modelos..."):
    grafoCompilado = cargar_motor_rag()

# 3. Inicializar ID único y nombre de archivo único para esta conversación
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "archivo_csv" not in st.session_state:
    marca_tiempo = datetime.now().strftime("%Y%m%d_%H%M%S")
    id_corto = st.session_state.thread_id[:8]
    st.session_state.archivo_csv = f"chat_{marca_tiempo}_{id_corto}.csv"

if "messages" not in st.session_state:
    st.session_state.messages = []

# Función para serializar y guardar la conversación actual en su CSV único
def guardar_conversacion_csv():
    filas = []
    for idx, msg in enumerate(st.session_state.messages, start=1):
        filas.append({
            "turno": idx,
            "thread_id": st.session_state.thread_id,
            "fecha_guardado": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "rol": msg["role"],
            "contenido": msg["content"],
            "confianza": msg.get("confianza", ""),
            "se_abstuvo": msg.get("se_abstuvo", False),
            # Guardamos las fuentes como JSON en una sola celda para no romper las columnas del CSV
            "fuentes": json.dumps(msg.get("fuentes", []), ensure_ascii=False)
        })

    df = pd.DataFrame(filas)
    ruta_completa = HISTORIAL_DIR / st.session_state.archivo_csv
    # utf-8-sig asegura que Excel abra bien los acentos y la ñ
    df.to_csv(ruta_completa, index=False, encoding="utf-8-sig")
    return ruta_completa

# 4. Barra lateral con configuración, guardar y nueva conversación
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

    st.divider()
    st.caption(f"Archivo actual: `{st.session_state.archivo_csv}`")

    # Botón para guardar la conversación actual en su archivo CSV
    if st.button("💾 Guardar conversación (CSV)", use_container_width=True):
        if not st.session_state.messages:
            st.warning("No hay mensajes en esta conversación para guardar.")
        else:
            ruta_guardada = guardar_conversacion_csv()
            st.success(f"Guardado en:\n`{ruta_guardada.name}`")

    # Botón para reiniciar memoria y generar un nuevo identificador de archivo
    if st.button("🗑️ Nueva conversación", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        marca_tiempo = datetime.now().strftime("%Y%m%d_%H%M%S")
        st.session_state.archivo_csv = f"chat_{marca_tiempo}_{st.session_state.thread_id[:8]}.csv"
        st.rerun()

# 5. Función auxiliar para mostrar fuentes (con comillas corregidas)
def mostrarFuentes(fuentes, confianza, se_abstuvo):
    if confianza:
        st.caption(f"Confianza del modelo: {confianza}")
    if se_abstuvo:
        st.warning("No se encontró info suficiente")
    if fuentes:
        with st.expander(f"Fuentes consultadas ({len(fuentes)})"):
            for fuente in fuentes:
                st.markdown(f"**{fuente['archivo']}**")
                st.write(f"Sección: {fuente['seccion']}")
                st.caption(f"ID del chunk: {fuente['id_chunk']}")

# 6. Mostrar historial visual del chat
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

    st.session_state.messages.append({
        "role": "assistant",
        "content": respuesta,
        "fuentes": fuentes,
        "confianza": confianza,
        "se_abstuvo": se_abstuvo
    })