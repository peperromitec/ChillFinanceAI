import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Noticias e Insights - ChillFinanceAI", layout="wide")
st.title("📰 Monitor de Noticias Financieras")

# 1. Cargar datos (ajusta la ruta según tu carpeta)
RUTA_DATOS = Path(__file__).resolve().parent.parent / "datos" / "noticias_1mb.json"

@st.cache_data
def cargar_noticias():
    df = pd.read_json(RUTA_DATOS)
    # Asegurar que exista la columna 'sentimiento' (por si aún no corres FinBERT/Gemini en todas)
    if "sentimiento" not in df.columns:
        # Valores de ejemplo si aún no etiquetas todo el dataset
        import numpy as np
        df["sentimiento"] = np.random.choice(["positive", "negative", "neutral"], size=len(df))
    if "confianza" not in df.columns:
        df["confianza"] = 0.85
    return df

df = cargar_noticias()

# Mapear sentimiento a etiquetas visuales en español
MAPA_SENTIMIENTO = {
    "positive": ("🟢 Buena noticia (Alcista)", "green"),
    "positivo": ("🟢 Buena noticia (Alcista)", "green"),
    "negative": ("🔴 Mala noticia (Bajista)", "red"),
    "negativo": ("🔴 Mala noticia (Bajista)", "red"),
    "neutral": ("⚪ Neutra", "gray"),
    "neutro": ("⚪ Neutra", "gray"),
}

# ==============================================================================
# FILTROS SUPERIORES
# ==============================================================================
col_f1, col_f2 = st.columns([2, 1])
with col_f1:
    busqueda = st.text_input("🔍 Filtrar noticias por palabra clave:", placeholder="Ej. inflation, Fed, Apple...")
with col_f2:
    filtro_sent = st.selectbox("Filtrar por impacto:", ["Todas", "positive", "negative", "neutral"])

df_filtrado = df.copy()
if busqueda:
    df_filtrado = df_filtrado[
        df_filtrado["texto"].str.contains(busqueda, case=False, na=False) |
        df_filtrado["titulo"].str.contains(busqueda, case=False, na=False)
    ]
if filtro_sent != "Todas":
    df_filtrado = df_filtrado[df_filtrado["sentimiento"].str.lower() == filtro_sent]

st.divider()

# ==============================================================================
# LAYOUT PRINCIPAL: BARRAS DE NOTICIAS (IZQUIERDA) + INSIGHTS (DERECHA)
# ==============================================================================
col_noticias, col_insights = st.columns([0.65, 0.35], gap="large")

# --- COLUMNA IZQUIERDA: TARJETAS / BARRAS DE NOTICIAS ---
with col_noticias:
    st.subheader(f"Feed de Noticias ({len(df_filtrado)} encontradas)")
    
    # Mostrar las primeras 15 para mantener la interfaz rápida
    for _, fila in df_filtrado.head(15).iterrows():
        sent_raw = str(fila["sentimiento"]).lower()
        etiqueta, color = MAPA_SENTIMIENTO.get(sent_raw, ("⚪ Neutra", "gray"))
        
        # Contenedor con borde tipo "barra/tarjeta"
        with st.container(border=True):
            c_titulo, c_badge = st.columns([0.72, 0.28])
            with c_titulo:
                st.markdown(f"**{fila['titulo']}**")
            with c_badge:
                st.markdown(f":{color}[**{etiqueta}**]")
            
            # Descripción recortada + opción para leer completa
            texto_completo = str(fila["texto"])
            resumen = texto_completo[:220] + "..." if len(texto_completo) > 220 else texto_completo
            st.write(resumen)
            
            if len(texto_completo) > 220:
                with st.expander("Leer noticia completa"):
                    st.write(texto_completo)

# --- COLUMNA DERECHA: PANEL DE INSIGHTS ---
with col_insights:
    st.subheader("📊 Insights del Mercado")
    
    with st.container(border=True):
        total = len(df_filtrado)
        buenas = df_filtrado["sentimiento"].str.lower().isin(["positive", "positivo"]).sum()
        malas = df_filtrado["sentimiento"].str.lower().isin(["negative", "negativo"]).sum()
        
        # Métricas clave
        m1, m2 = st.columns(2)
        m1.metric("🟢 Buenas", f"{buenas}", f"{(buenas/total*100):.1f}%" if total else "0%")
        m2.metric("🔴 Malas", f"{malas}", f"-{(malas/total*100):.1f}%" if total else "0%", delta_color="inverse")
        
        st.divider()
        
        # Gráfica rápida de distribución de sentimiento
        st.markdown("**Distribución de Sentimiento**")
        conteo = df_filtrado["sentimiento"].value_counts()
        st.bar_chart(conteo, height=220)
        
        st.divider()
        
        # Resumen ejecutivo automático del bloque filtrado
        st.markdown("**💡 Lectura Rápida**")
        if total == 0:
            st.info("No hay noticias con los filtros actuales.")
        elif buenas > malas:
            st.success(f"Predomina un tono **optimista** ({buenas} positivas vs {malas} negativas) en las noticias filtradas.")
        elif malas > buenas:
            st.error(f"Predomina un tono de **cautela/riesgo** ({malas} negativas vs {buenas} positivas) en las noticias filtradas.")
        else:
            st.warning("El sentimiento del mercado está **dividido / neutral** en esta selección.")