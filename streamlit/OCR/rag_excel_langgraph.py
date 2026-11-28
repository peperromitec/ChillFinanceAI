import os
from pathlib import Path
from typing import List, TypedDict

import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph

# Configura tu API Key (puedes sustituir por ChatOllama / OllamaEmbeddings si lo quieres local)
os.environ["OPENAI_API_KEY"] = "tu-api-key-aqui"

BASE_DIR = Path(__file__).resolve().parent
EXCEL_DIR = BASE_DIR / "excel"

# Almacén en memoria para no serializar objetos pesados dentro del State de LangGraph
VECTOR_STORE_CACHE = {}


# 1. Definición del Estado (solo tipos primitivos serializables)
class ExcelRAGState(TypedDict):
    excel_dir: str
    question: str
    table_documents: List[dict]  # [{"source": "tabla_1.xlsx", "content": "| col1 | ..."}]
    retrieved_context: str
    answer: str


# 2. Nodo 1: Leer los Excel y convertirlos a Markdown tabular
def load_excel_node(state: ExcelRAGState) -> dict:
    folder = Path(state["excel_dir"])
    excel_files = sorted(folder.glob("*.xlsx"))
    parsed_tables = []

    for file_path in excel_files:
        # sheet_name=None lee todas las pestañas si el libro tiene varias
        sheets = pd.read_excel(file_path, sheet_name=None)
        for sheet_name, df in sheets.items():
            # Limpiar filas y columnas completamente vacías
            df = df.dropna(how="all").dropna(axis=1, how="all").fillna("")
            if df.empty:
                continue

            md_table = df.to_markdown(index=False)
            parsed_tables.append({
                "source": f"{file_path.name} (Hoja: {sheet_name})",
                "content": md_table,
            })

    return {"table_documents": parsed_tables}


# 3. Nodo 2: Indexar las tablas en FAISS preservando encabezados
def index_tables_node(state: ExcelRAGState) -> dict:
    docs = [
        Document(
            page_content=f"### Fuente: {item['source']}\n\n{item['content']}",
            metadata={"source": item["source"]},
        )
        for item in state["table_documents"]
    ]

    # Si una tabla financiera es muy larga (ej. > 40 filas), la dividimos por saltos de línea
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200,
        separators=["\n\n", "\n", " "],
    )
    splits = splitter.split_documents(docs)

    vectorstore = FAISS.from_documents(splits, OpenAIEmbeddings())
    VECTOR_STORE_CACHE[state["excel_dir"]] = vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )
    return {}


# 4. Nodo 3: Recuperar las tablas relevantes para la pregunta
def retrieve_node(state: ExcelRAGState) -> dict:
    retriever = VECTOR_STORE_CACHE[state["excel_dir"]]
    relevant_docs = retriever.invoke(state["question"])

    context_blocks = []
    for i, doc in enumerate(relevant_docs, 1):
        fuente = doc.metadata.get("source", "Desconocida")
        context_blocks.append(f"[Tabla {i} - {fuente}]\n{doc.page_content}")

    return {"retrieved_context": "\n\n---\n\n".join(context_blocks)}


# 5. Nodo 4: Razonamiento financiero sobre las cifras recuperadas
def analyze_node(state: ExcelRAGState) -> dict:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    prompt = ChatPromptTemplate.from_template(
        "Eres un analista financiero. Responde la pregunta basándote ÚNICAMENTE "
        "en las tablas extraídas proporcionadas.\n"
        "Reglas:\n"
        "- Cita el archivo fuente (ej. tabla_1.xlsx) de cada cifra.\n"
        "- Si realizas sumas, restas o variaciones porcentuales, muestra el cálculo paso a paso.\n"
        "- Si el dato no aparece en las tablas, indícalo explícitamente.\n\n"
        "Tablas:\n{context}\n\n"
        "Pregunta: {question}"
    )

    response = (prompt | llm).invoke({
        "context": state["retrieved_context"],
        "question": state["question"],
    })

    return {"answer": response.content}


# 6. Ensamblaje del Grafo
builder = StateGraph(ExcelRAGState)

builder.add_node("load_excel", load_excel_node)
builder.add_node("index_tables", index_tables_node)
builder.add_node("retrieve", retrieve_node)
builder.add_node("analyze", analyze_node)

builder.add_edge(START, "load_excel")
builder.add_edge("load_excel", "index_tables")
builder.add_edge("index_tables", "retrieve")
builder.add_edge("retrieve", "analyze")
builder.add_edge("analyze", END)

graph = builder.compile()


# 7. Prueba de ejecución
if __name__ == "__main__":
    resultado = graph.invoke({
        "excel_dir": str(EXCEL_DIR),
        "question": "¿Qué conceptos y montos principales aparecen en las tablas extraídas?",
    })
    print(resultado["answer"])