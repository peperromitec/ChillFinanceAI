import streamlit as st
import json
from chillfinanceai.agente import generar_plan_inversion
from chillfinanceai.google_calendar import agregar_plan_inversion
from pathlib import Path

# Ruta donde se guardará automáticamente el último plan generado
ARCHIVO_CACHE = Path("ultimo_plan_inversion.json")

# 1. Función con caché en memoria: si los 'datos' no cambian, NO vuelve a llamar a la API
@st.cache_data(show_spinner=False)
def obtener_plan_cacheado(datos_json: str) -> dict:
    datos = json.loads(datos_json)
    return generar_plan_inversion(datos)

# 2. Al iniciar o recargar la página, cargar automáticamente el JSON guardado en disco si existe
if "resultado" not in st.session_state and ARCHIVO_CACHE.exists():
    with open(ARCHIVO_CACHE, "r", encoding="utf-8") as f:
        st.session_state["resultado"] = json.load(f)

st.set_page_config(page_title="Inversiones Seguras en México", page_icon="💰", layout="wide")

st.title("💰 Alternativas de Inversión Segura y Tasa Real")
st.subheader("Comparativa de instrumentos de renta fija en México y planeación inteligente.")

def tarjeta_instrumento(titulo: str, respaldo: str, descripcion: str, riesgo: str, plazo: str, color_riesgo: str = "green"):
    with st.container(border=True):
        st.subheader(titulo)
        st.caption(f"🛡️ **Respaldo:** {respaldo}")
        
        c_riesgo, c_plazo = st.columns(2)
        with c_riesgo:
            st.markdown(f"**Riesgo:** :{color_riesgo}[{riesgo}]")
        with c_plazo:
            st.markdown(f"**Plazo:** {plazo}")
            
        with st.expander("Ver detalles y ventajas"):
            st.write(descripcion)

# --- SECCIÓN 1: TARJETAS INFORMATIVAS ---
col1, col2 = st.columns(2)

with col1:
    tarjeta_instrumento(
        titulo="1. Valores Gubernamentales",
        respaldo="Gobierno Federal (Cetesdirecto)",
        descripcion=(
            "**CETES, BONDDIA, UDIBONOS y BONOS M.** La máxima seguridad en México desde $100 MXN sin comisiones. "
            "BONDDIA ofrece liquidez diaria, mientras que los UDIBONOS protegen tu dinero contra la inflación pagando una tasa real fija."
        ),
        riesgo="Muy Bajo",
        plazo="Diario a 30 años",
        color_riesgo="green"
    )

with col2:
    tarjeta_instrumento(
        titulo="2. Bancos (Pagarés y Cuentas)",
        respaldo="Seguro IPAB (~$3.5 millones MXN)",
        descripcion=(
            "**PRLV, CEDES y cuentas digitales con rendimiento** (Nu, Openbank, Revolut, Banregio, Hey Banco). "
            "Ofrecen disponibilidad 24/7 en cuentas a la vista o tasas fijas amarradas a plazos con una cobertura de seguro muy amplia."
        ),
        riesgo="Bajo",
        plazo="24/7 o 7 a 365 días",
        color_riesgo="green"
    )

col3, col4 = st.columns(2)

with col3:
    tarjeta_instrumento(
        titulo="3. SOFIPOs",
        respaldo="Seguro PROSOFIPO (~$224,000 MXN)",
        descripcion=(
            "**Finsus, Supertasas, Kubo, Stori, Klar y DiDi Cuenta.** Suelen pagar tasas superiores a CETES y bancos. "
            "Además, las ganancias están **exentas de ISR** hasta por 5 UMAs anualizadas (~$200,000 MXN). "
            "Se recomienda invertir dentro del límite del seguro y verificar que estén en Categoría 1 del NICAP."
        ),
        riesgo="Bajo - Moderado",
        plazo="24/7 o hasta 2 años",
        color_riesgo="blue"
    )

with col4:
    tarjeta_instrumento(
        titulo="4. Fondos de Deuda Corto Plazo",
        respaldo="Activos gubernamentales / AAA",
        descripcion=(
            "**Smart Cash (GBM), Cash Up (Fintual), Actinver o BlackRock.** Portafolios administrados por casas de bolsa "
            "que invierten casi en su totalidad en CETES y deuda bancaria de alta calidad. Brindan liquidez en días hábiles y reinversión automática."
        ),
        riesgo="Bajo",
        plazo="Días hábiles",
        color_riesgo="green"
    )

st.divider()

# --- SECCIÓN 2: FORMULARIO UNIFICADO (PROYECCIÓN + AGENTE IA) ---
st.subheader("🤖 Planeador y Calendarizador de Inversiones")
st.caption("Configura tu capital, horizonte e instrumentos de interés para proyectar y generar tu estrategia.")

# Mapeo limpio para convertir la selección del slider a meses y años
HORIZONTES_MAP = {
    "1 mes": {"meses": 1, "anios": 1/12},
    "3 meses": {"meses": 3, "anios": 0.25},
    "6 meses": {"meses": 6, "anios": 0.5},
    "1 año": {"meses": 12, "anios": 1},
    "3 años": {"meses": 36, "anios": 3},
    "5 años": {"meses": 60, "anios": 5},
    "10 años": {"meses": 120, "anios": 10},
}

OPCIONES_INSTRUMENTOS = [
    "Valores Gubernamentales (CETES / BONDDIA / UDIBONOS)",
    "Bancos (Pagarés y Cuentas a la vista)",
    "SOFIPOs",
    "Fondos de Deuda Corto Plazo"
]

with st.form("form_inversion", border=True):
    # Fila 1: Monto inicial y Slider de horizonte
    f_col1, f_col2 = st.columns(2, gap="medium")
    with f_col1:
        capital = st.number_input(
            "Monto inicial a invertir ($ MXN)",
            min_value=100.0,
            value=20000.0,
            step=500.0,
            format="%.2f"
        )
    with f_col2:
        plazo_seleccionado = st.select_slider(
            "Horizonte de inversión",
            options=list(HORIZONTES_MAP.keys()),
            value="1 año"
        )

    # Fila 2: Perfil de riesgo y Necesidad de liquidez
    f_col3, f_col4 = st.columns(2, gap="medium")
    with f_col3:
        perfil = st.selectbox(
            "Perfil de riesgo",
            ["Conservador", "Moderado", "Agresivo"],
            index=0
        )
    with f_col4:
        liquidez = st.selectbox(
            "¿Cuándo necesitas disponer de tu dinero?",
            ["Inmediatamente (Fondo de emergencia)", "En 3 meses", "En 6 meses", "Al vencimiento del plazo"]
        )

    # Fila 3: Selección múltiple (enlazada con las tarjetas superiores)
    objetivos = st.multiselect(
        "¿Qué categorías de instrumentos te interesan?",
        options=OPCIONES_INSTRUMENTOS,
        default=["Valores Gubernamentales (CETES / BONDDIA / UDIBONOS)"]
    )

    generar = st.form_submit_button("Generar estrategia y proyección con Gemini", type="primary", use_container_width=True)

# --- PROCESAMIENTO Y RESULTADOS ---
# --- PROCESAMIENTO Y RESULTADOS ---
if generar:
    if not objetivos:
        st.warning("⚠️ Selecciona al menos una categoría de instrumento para armar tu estrategia.")
    else:
        info_tiempo = HORIZONTES_MAP[plazo_seleccionado]
        
        # ESTA DEFINICIÓN DEBE ESTAR AQUÍ ANTES DEL TRY:
        datos = {
            "capital": capital,
            "moneda": "MXN",
            "perfil_riesgo": perfil,
            "horizonte_etiqueta": plazo_seleccionado,
            "horizonte_meses": info_tiempo["meses"],
            "horizonte_anios": info_tiempo["anios"],
            "instrumentos_interes": objetivos,
            "necesidad_liquidez": liquidez
        }

        st.info(
            f"📊 Analizando **${capital:,.2f} MXN** a un plazo de **{plazo_seleccionado}** "
            f"({info_tiempo['meses']} meses) | Perfil: **{perfil}**"
        )

        try:
            with st.spinner("Consultando estrategia (o recuperando caché)..."):
                resultado = obtener_plan_cacheado(json.dumps(datos, sort_keys=True))

            total = sum(x["monto"] for x in resultado["recomendaciones"])

            if total > capital:
                st.error("La distribución sugerida excede el capital disponible.")
            else:
                st.session_state["resultado"] = resultado

                with open(ARCHIVO_CACHE, "w", encoding="utf-8") as f:
                    json.dump(resultado, f, ensure_ascii=False, indent=4)

                st.success("✅ ¡Estrategia lista y guardada localmente!")

        except Exception as e:
            st.error(f"Error al generar estrategia: {e}")

# ==========================================================================================
# Resultados persistentes y Calendarización en Google Calendar
# ==========================================================================================
if "resultado" in st.session_state:
    resultado_guardado = st.session_state["resultado"]

    st.subheader("Tu estrategia recomendada")
    st.json(resultado_guardado)

    col_descarga, col_calendar = st.columns(2)

    with col_descarga:
        st.download_button(
            label="📥 Descargar estrategia JSON",
            data=json.dumps(resultado_guardado, ensure_ascii=False, indent=4),
            file_name="estrategia_inversion.json",
            mime="application/json",
            use_container_width=True
        )

    with col_calendar:
        agendar = st.button("📅 Agregar a Google Calendar", type="primary", use_container_width=True)

    if agendar:
        try:
            with st.spinner("Conectando con Google Calendar..."):
                enlaces = agregar_plan_inversion(resultado_guardado)

            st.success(f"Se crearon {len(enlaces)} eventos en tu calendario.")

            for i, enlace in enumerate(enlaces):
                st.link_button(
                    f"Abrir evento {i + 1}",
                    enlace
                )

        except Exception as e:
            st.error(f"Error al agendar en Google Calendar: {e}")