
## Arquitectura Completa del Sistema (Multi-Agente + RAG + NLP)

```mermaid
flowchart TD
    %% Estilos por capa
    classDef ui fill:#1e293b,stroke:#38bdf8,stroke-width:2px,color:#f8fafc
    classDef nlp fill:#312e81,stroke:#a5b4fc,stroke-width:2px,color:#f8fafc
    classDef agent fill:#0f172a,stroke:#818cf8,stroke-width:2px,color:#f8fafc
    classDef data fill:#064e3b,stroke:#34d399,stroke-width:2px,color:#f8fafc
    classDef ext fill:#3b0764,stroke:#c084fc,stroke-width:2px,color:#f8fafc

    subgraph Frontend["Interfaz de Usuario (Streamlit)"]
        UI_Chat["Chat Financiero\n(Historial + thread_id)"]:::ui
        UI_News["Monitor de Noticias\n(Análisis de Sentimiento)"]:::ui
        UI_Plan["Planificador de Inversión\n(Calendario)"]:::ui
        UI_Metrics["Dashboard de Métricas\n(BLEU / ROUGE)"]:::ui
    end

    subgraph NLP["Módulo NLP (Clasificación y Procesamiento)"]
        NLP_Intent["Clasificador de Intención\n(LoRA / FinBERT / Transformer)"]:::nlp
        NLP_Sent["Análisis de Sentimiento\n(Positivo / Neutral / Negativo)"]:::nlp
        NLP_Emb["Embeddings Multilingües\n(Sentence-Transformers)"]:::nlp
    end

    subgraph Agentes["Sistema Multi-Agente (LangGraph - src/chillfinanceai)"]
        Guard_In["guardrails.py\n(Validación de entrada y alcance)"]:::agent
        Router["grafo.py (Orquestador / Router)\nMemoria por thread_id"]:::agent
        Ag_RAG["Agente Analista BMV\n(Consulta Estados Financieros)"]:::agent
        Ag_News["Agente de Noticias\n(Resumen + Impacto de Mercado)"]:::agent
        Ag_Plan["agente.py\n(Agente Asesor / Plan de Inversión)"]:::agent
        LLM["Generador LLM\n(Gemini API / Qwen Local)"]:::agent
    end

    subgraph Datos["Bases de Conocimiento y Persistencia"]
        DB_BMV["Base BMV (.md / .json)\n15 Emisoras + Casos"]:::data
        DB_News["Base de Datos de Noticias\n(notice.py / Titulares y Artículos)"]:::data
        Vec_Store["Índice Vectorial\n(Chunks BMV + Noticias)"]:::data
        CSV_Logs["datos/conversaciones/*.csv\n& datos/casos_prueba.csv"]:::data
    end

    subgraph Externos["Servicios y Fuentes Externas"]
        GCal["Google Calendar API\n(google_calendar.py / OAuth 2.0)"]:::ext
        Web_News["Fuentes Financieras / RSS\n(Alimentación de Noticias)"]:::ext
    end

    %% Flujo de ingestión y vectorización
    DB_BMV --> NLP_Emb
    Web_News --> DB_News
    DB_News --> NLP_Sent
    DB_News --> NLP_Emb
    NLP_Emb --> Vec_Store

    %% Flujo principal del Chat Multi-Agente
    UI_Chat -->|Consulta usuario| Guard_In
    Guard_In -.->|Fuera de alcance / Riesgo| UI_Chat
    Guard_In -->|Consulta válida| NLP_Intent
    NLP_Intent -->|Intención detectada| Router

    Router -->|Intención: Reportes BMV| Ag_RAG
    Router -->|Intención: Actualidad / Mercado| Ag_News
    Router -->|Intención: Estrategia / Plazos| Ag_Plan

    Ag_RAG <-->|Top-k chunks BMV| Vec_Store
    Ag_News <-->|Noticias + Polaridad| DB_News
    Ag_News <-->|Contexto semántico| Vec_Store

    Ag_RAG <-->|Contexto + Prompt| LLM
    Ag_News <-->|Contexto + Sentimiento| LLM
    Ag_Plan <-->|Perfil + Datos| LLM

    LLM -->|Respuesta fundamentada + Fuentes| Router
    Router -->|Respuesta + Confianza| UI_Chat
    UI_Chat -->|Guardar sesión| CSV_Logs

    %% Flujos complementarios (Noticias, Calendar y Evaluación)
    DB_News --> UI_News
    NLP_Sent --> UI_News
    UI_Plan -->|Solicitar plan| Ag_Plan
    Ag_Plan -->|Eventos generados| UI_Plan
    UI_Plan -->|Agendar vencimientos| GCal
    CSV_Logs --> UI_Metrics
```

## Estrategia de despliegue

### Estrategia de Despliegue y Escalamiento por Fases
El despliegue de ChillFinanceAI sigue una arquitectura evolutiva en dos etapas diseñada para minimizar costos iniciales durante la validación del producto (MVP) y garantizar alta disponibilidad, concurrencia y elástico crecimiento computacional conforme aumenta el volumen de usuarios.

Fase 1: Validación y Tráfico Inicial — Streamlit Community Cloud (Costo $0)
En una primera etapa, la aplicación se despliega en Streamlit Community Cloud conectada directamente al repositorio de GitHub, operando bajo un esquema serverless ligero sin costo de infraestructura.

Justificación técnica y financiera: Permite publicar rápidamente la interfaz multi-página (Chat RAG, Monitor de Noticias, Planificador con Google Calendar y Dashboard de Métricas) sin invertir en servidores dedicados ni configuración de redes durante la etapa de pruebas y adopción temprana.

Arquitectura en esta fase:

La inferencia pesada del lenguaje se delega a APIs externas (Gemini API) para no saturar la memoria RAM del contenedor gratuito (limitado típicamente a ~1 GB–2.7 GB de RAM).

El índice vectorial ligero (Sentence-Transformers + base BMV/noticias) se carga en caché (@st.cache_resource) para compartirse entre sesiones activas.

Limitaciones y detonadores de migración:

Hibernación por inactividad: Los contenedores entran en reposo tras periodos sin tráfico, provocando latencia de arranque en frío (cold start).

Concurrencia y almacenamiento efímero: Al compartir recursos de CPU/RAM en una sola instancia y carecer de almacenamiento persistente garantizado en disco ante reinicios, un aumento simultáneo de usuarios realizando consultas RAG o escribiendo historiales CSV degrada los tiempos de respuesta.

Fase 2: Crecimiento y Alta Demanda — Azure Container Apps (Escalamiento Elástico)
Una vez superada la validación inicial y al registrar una mayor afluencia de tráfico concurrente, el sistema se empaqueta en contenedores Docker y se migra a Azure Container Apps, desacoplando la interfaz de usuario del motor de procesamiento y la persistencia.

¿Por qué Azure Container Apps?

Autoescalado basado en demanda (KEDA): Ajusta automáticamente el número de réplicas de contenedores de 0 a N instancias según las peticiones HTTP concurrentes, el uso de CPU/memoria o colas de procesamiento, cobrando únicamente por los segundos de cómputo consumidos.

Desacoplamiento de microservicios: Permite separar en contenedores independientes el Frontend (Streamlit) del Backend Agéntico / API (FastAPI + LangGraph + NLP), evitando que una consulta compleja de múltiples documentos bloquee la interfaz de otros usuarios.

Soporte para inferencia híbrida y modelos locales: Permite asignar perfiles de cómputo con mayor RAM o GPU bajo demanda si se decide ejecutar modelos locales (Qwen o clasificadores LoRA/FinBERT) sin depender exclusivamente de APIs externas.

# Estimación de costos
Estos costos son variables pero aproximadamente al desplegar este proyecto los costos podrian verse aprox. así

Modelo	Precio (USD por millón: entrada / salida)	Costo por consulta	3,000 consultas al mes
Gemini 3.5 Flash	$1.50 / $9.00	$0.00495 USD	$14.85 USD (~$275 MXN)
Claude Haiku 5.5	$0.10 / $0.50	$0.00030 USD	$0.90 USD (~$17 MXN)(Si bien no se usó se investigo debido a que puede ser otro modelo que se puede usar)
Modelo local (Qwen2.5-0.5B / Colab)	Sin costo por token	$0.00000 USD	$0.00 USD en local (o costo por hora de GPU si se despliega en la nube)

# Consideración de monitoreo

Monitoreo semanal en producción: En ChillFinanceAI se auditarían semanalmente cuatro indicadores operativos directamente desde los registros de sesión (datos/conversaciones/*.csv) y los logs de inferencia: (1) la tasa de pulgar abajo (feedback negativo del usuario sobre la utilidad de las recomendaciones de inversión y el análisis de sentimiento de noticias), activando una alerta si supera el 15% en una ventana de 7 días; (2) la tasa de abstención (se_abstuvo == True), disparando revisión del retriever o ampliación del corpus si rebasa el 25% en consultas financieras válidas; (3) la latencia de respuesta (percentil 95 o p95) tanto del chat RAG como del pipeline de métricas y noticias, alertando si supera los 6 segundos por consulta; y (4) el costo diario de API, enviando una notificación preventiva si excede los $1.00 USD/día (~$18.50 MXN, equivalente al doble del promedio proyectado de $0.50 USD/día para 3,000 consultas mensuales) para ajustar dinámicamente el tope de tokens de salida o enrutar tráfico al modelo local.