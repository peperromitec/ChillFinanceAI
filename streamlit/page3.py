import streamlit as st
st.title("💰 Cálculo de CETES y Tasa de Interés Real")
st.subheader("Información de inversión y cálculo de rendimiento de CETES y tasa de interés real en México.")
def tarjeta_instrumento(titulo: str, descripcion: str, riesgo: str, plazo: str, color_riesgo: str = "green"):
    with st.container(border=True):
        st.subheader(titulo)
        
        c_riesgo, c_plazo = st.columns(2)
        with c_riesgo:
            st.markdown(f"**Riesgo:** :{color_riesgo}[{riesgo}]")
        with c_plazo:
            st.markdown(f"**Plazo:** {plazo}")
            
        # Desplegable para mostrar la descripción como caption
        with st.expander("Ver descripción"):
            st.caption(descripcion)

col1,col2,col3 = st.columns(3)
with col1:
        tarjeta_instrumento(
        titulo="CETES a 28 días",
        descripcion="Certificados de la Tesorería respaldados por el Gobierno Federal. Ideales para liquidez mensual y preservación de capital.",
        riesgo="Bajo",
        plazo="28 días",
        color_riesgo="green"
    )
with col2:
    tarjeta_instrumento(
        titulo="CETES a 28 días",
        descripcion="Certificados de la Tesorería respaldados por el Gobierno Federal. Ideales para liquidez mensual y preservación de capital.",
        riesgo="Bajo",
        plazo="28 días",
        color_riesgo="green"
    )
with col3:
    tarjeta_instrumento(
        titulo="Tasa de interés real",
        descripcion="Tasa de interés real después de ajustar por inflación.",
        riesgo="Bajo",
        plazo="Anual",
        color_riesgo="green"
    )
st.divider()
col5, col6 = st.columns(2, gap="medium")

st.subheader("Calculo y proyección de la tasa de interés real en México.")

with col5:
    dinero = st.number_input("Monto a invertir", min_value=1000.0, value=20000.0, step=100.0, format="%.2f")
with col6:
    plazo = st.select_slider(options = ("1 año", "3 años", "5 años", "10 años"), label = "Plazo de inversión")

if plazo == "1 año":
    st.table(data = None, border = True,)

if plazo == "3 años":
    st.table(data = None, border = True,)

if plazo == "5 años":
    st.table(data = None, border = True,)

if plazo == "10 años":
    st.table(data = None, border = True,)