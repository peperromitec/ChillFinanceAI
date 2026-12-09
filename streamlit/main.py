import streamlit as st

dashboard = st.Page(
    "page1.py",
    title="Chatbot",
    icon="📊",
    default=True
)

analisis = st.Page(
    "page2.py",
    title="Noticias financieras",
    icon="📈"
)

cetes = st.Page(
    "page3.py",
    title="Cetes Calculation",
    icon="💰"
)
metricas = st.Page(
    "page4.py",
    title="Metrics",
    icon="📊"
)
pg = st.navigation([dashboard, analisis, cetes, metricas])

pg.run()