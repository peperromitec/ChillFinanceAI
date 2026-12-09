ChillFinancesAI es un asistente financiero especializado en la consulta mediante un RAG enrutado así como la recomendación de inversiones a traves de un agente que calendariza tus inversiones. 
Esta dirigido a clientes de empresas financieras que buscan invertir de empresas públicas, así como este es un prototipo también puede ser de interés para profesores así como estudiantes de inteligencia artificial. 

Requisitos:
Para ejecutar este proyecto se necesita 
Python 3.13
Git 
Gestor de paquetes uv. 
Conexión a internet 
Una clave de API de google gemini (nosostros utilizamos una gratuita que poniamos como variable sobre el entorno por lo que no esta en nuestros archivos)

Instalación 
Se necesita clonar el repositorio de ChillFinanceAI y abrir una nueva terminal dentro se debe de instalar el gestor de paquetes uv
    pip install uv
Luego se deben instalar las dependencias del proyecto 
    uv sync --python 3.13

El gestor creará el entornno virtual e intalará las dependencias definidas 

Configuración de la API key
ChillFinanceAI utiliza la API de Google Gemini para conseguirla haz lo siguiente 

1. Accede a Google AI Studio 
2. Inicia con tu sesión de google 
3. Selecciona la opción de crear una API key 
4. Copia la clave generada y ejecuta el siguiente comando en tu terminal (sobre el entorno)
    GEMINI_API_KEY = "apikey"
    esto asegura que no se comparta la clave en nuestros pushes
5. selecciona gemini como proveedor 
    PROVEEDOR_LLM = "gemini"

Ejecución desde la terminal 
Desde la carpeta principal del proyecto con el siguiente comando se ejecutará el proyecto
    uv run --python 3.13 --no-sync streamlit run streamlit/main.py

y se podrá visualziar en en navegador con la liga que salga en la terminal 

También se puede ejecutar desde la terminal, interactuando con el sistema mediante el siguiente comando 
    uv run --python 3.13 --no-sync python -m src.chillfinanceai.grafo

Como funciona
1. El usuario hace una consulta
2. Los guardrails de entrada validan la consulta
3. El clasificador ajustado con LoRA identifica la intención del usuario 
4. LangGraph dirige la consulta hacia el nodo correspondiente
5. ChromaDB recupera los fragmentos de info 
6. Se verifica la relevancia 
7. El modelo genera una respuesta
8. Se valida la estructura de la respuesta y referencia
9. Se presenta la respuesta al usuario 

Ejemplo: 
¿Cuáles fueron los ingresos de CasitaInc en 2025?

Respuesta esperada:



Evalución del sistema 
Se divide en dos la evaluación de este proyecto las pruebas funcionales y una evaluación cuantitativa mediante métricas automaticas de generación de texto (BLEU y Rouge)

Para ejecutar las pruebas se utiliza el siguiente comando en la terminal (sobre el enviroment)
    uv run python -m chillfinanceai.pruebas
Estas pruebas son la recuperación semántica la relevancia de chunks, errores temporables de API y mecanismo de reintentos con jitter, errores permanentes de API para no generar reintentos inecesarios y Puebas de punta a punta para evaluar el flujo completo mediante tres preguntas en el dominio y una fuera de tema

Para ejecutar las pruebas de guardrails se utiliza el siguiente comando 
    uv run python -m chillfinanceai.guardrails
Estas son pruebas de limite de caracteres, detección de intentos de promptinjection y enmascaramiento de datos. 

Evaluación mediante métricas automáticas 
Se utiliza BLEU y ROUGE para evaluar la similitud entre respuestas generadas por el sistema y respuestas de referencia 
Para ejecutarlo se necesita 
1. Ejecutar ChillFinanceAI 
2. Mantener abierta la terminal donde se está ejecutando 
3. Abrir una segunda terminal mediante la opción de Split terminal 
4. Verificar que la api key este configurada en la segunda terminal 
5. Ejecutar los archivos mediante los siguientes comandos
Rouge: 
    uv run python -m chillfinanceai.evaluacionRouge
BLEU: 
    uv run python -m chillfinanceai.evaluacionBLEU


Limitaciones conocidas y fuentes de información 
1. El sistema depende de los documentos almacenados 
2. No se actualiza en tiempo real 
3. La recuperación puede presentar dificultades a la hora de identificar nombres como abreviaturas o empresas que tiene nombres similares
4. El clasificador de intenciones puede cometer errores ante consultas ambiguas o fuera de su entrenamiento 
5. Los calculos generados ppor la inteligencia artificial puede tener errores y deben verificarse
6. Los guardrails no garantiza todos los intentos de prompt injection
7. La generación de respuestas mediante Gemini depende del proveedor por lo que tiene una limitación de respuesta 
8. La validación de referencias comprueba si es que estan dentro del contexto recuperado por el RAG pero no se garantiza la validación de la exactitud de las afirmaciones 
9. El nivel de confianza es generado por el modelo y no representa una probabilidad calibrada
10. ChillFinanceAI no sustituye el asesoramiento financiero profesiona y no debe ser usado sin supervisión humana

Fuentes de información se encuentran en el archivo fuentes.csv dentro de la carpeta datos 
