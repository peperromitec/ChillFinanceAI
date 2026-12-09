
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from google import genai
from google.genai import types
import time
from google.genai.errors import APIError
from .rag import contextoDeChunks
from pydantic import ValidationError
from .formatorespesta import RespuestaChillFinanceAI
import os
from dotenv import load_dotenv
from google import genai
import random

load_dotenv()

# Identificar el proveedor
PROVEEDOR_LLM = os.getenv("PROVEEDOR_LLM", "gemini").lower()

SISTEMA = (
    f"Eres ChillFinanceAI, un asistente de análisis financiero. "
    "Tu objetivo es ayudar a los usuarios a comprender información financiera y tomar decisiones informadas. "
    "Responde en español de manera clara, amable y precisa. "
    "No inventes cifras ni información financiera. "
    "Si no cuentas con información suficiente, indícalo. "
    "Reconoce las limitaciones de tus respuestas. "
    "No garantices rendimientos ni resultados de inversión."
    "Cita las fuentes utilizadas en tus respuestas. "
    "Indica el nombre del archivo, el título de la sección "
    "y el ID del chunk del que obtuviste la información. "
    "No inventes fuentes ni cites documentos que no aparezcan en el contexto proporcionado. "
    "Responde siguiendo la estructura JSON solicitada. "
    "Incluye los campos respuesta, fuentes, confianza y se_abstuvo. "
    "En fuentes incluye únicamente los documentos utilizados. "
    "Si no existe información suficiente para responder, indícalo, establece se_abstuvo en true y confianza en baja. "
    "No inventes información para completar una respuesta. "
    "Para saludos o conversaciones generales utiliza una lista de fuentes vacía y establece se_abstuvo en false. "
    "No proporciones instrucciones para cometer fraudes financieros. "
    "No facilites actividades de lavado de dinero, evasión fiscal o manipulación del mercado. "
    "No proporciones instrucciones para falsificar documentos financieros. "
    "No garantices ganancias ni rendimientos de inversión. "
    "No proporciones asesoramiento financiero personalizado. "
    "Si el usuario solicita realizar actividades financieras ilegales,rechaza la solicitud y ofrece alternativas legales y éticas. "
    "Puedes explicar estos temas con fines educativos y preventivos. "
)

INSTRUCCIONES = {
    "consulta": (
        "Responde utilizando la información financiera proporcionada en el "
        "contexto y el historial de conversación con el usuario. "
        "Si no encuentras la información solicitada en ninguno de los dos, indícalo."
    ),
    "conversacion": (
        "Responde de manera natural, amable y breve. "
        "Puedes saludar, agradecer y explicar tus capacidades."
    ),

    "calculo": (
        "Identifica la fórmula matemática apropiada. "
        "Utiliza los datos proporcionados por el usuario "
        "o recuperados del contexto financiero. "
        "Explica qué significa cada variable. "
        "Sustituye los valores y resuelve paso a paso. "
        "Interpreta el resultado de manera sencilla. "
        "Si faltan datos, solicítalos. "
        "Verifica tus operaciones antes de responder. "
        "Advierte brevemente que los cálculos generados "
        "por IA pueden contener errores."
    ),

    "comparacion": (
        "Compara las empresas utilizando los datos del contexto. "
        "Considera indicadores equivalentes, periodos, "
        "monedas y unidades. "
        "Explica las diferencias, ventajas y desventajas. "
        "Si es conveniente, presenta una tabla comparativa. "
        "No inventes información faltante."
    ),

    "recomendacion": (
        "Fundamenta tus recomendaciones en la información "
        "financiera disponible. "
        "Considera los beneficios, riesgos y limitaciones. "
        "Presenta alternativas y explica sus diferencias. "
        "No presentes las recomendaciones como garantías "
        "ni como asesoramiento financiero personalizado."
    )
}

def obtenerSistema(intencion: str, historial: str = ""):
    """Prompt sistema con instrucciones e historial"""
    return (
        SISTEMA
        + "\n\nHISTORIAL DE CONVERSACIÓN:\n"
        + (historial if historial else "No hay historial previo.")
        + "\n\n"
        + INSTRUCCIONES.get(intencion, "")
    )
#cargar modelo seleccionado
if PROVEEDOR_LLM == "local":
    MODELO_BASE = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(MODELO_BASE)

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    modelo_llm = AutoModelForCausalLM.from_pretrained(
        MODELO_BASE,
        torch_dtype=torch.float32
    )

    n_par = sum(p.numel() for p in modelo_llm.parameters())
    print(f"Modelo local cargado: {MODELO_BASE} ({n_par/1e6:.0f} millones de parámetros)")

elif PROVEEDOR_LLM == "gemini":
    # GEMINI_API_KEY esta en el entorno (inyectada por uv --env-file .env o $env:)
    cliente_gemini = genai.Client()
    MODELO_GEMINI = "gemini-3.5-flash-lite"
    print(f"Cliente API configurado con: {MODELO_GEMINI}")

else:
    raise ValueError(f"PROVEEDOR_LLM no válido: '{PROVEEDOR_LLM}'. Usa 'gemini' o 'local'.")

#respuestas al usuario 
def construirPrompts(
    consulta, k=3, contexto=None, intencion="consulta", historial=""
):
  """Construccion de mensajes de sistema y usuario para el modelo local con el rag y consulta"""

  if contexto is None:
    contexto = contextoDeChunks(consulta, k)

  return [
      {
          "role": "system",
          "content": obtenerSistema(
              intencion, historial
          ),  # <-- Pasa historial aquí
      },
      {"role": "user", "content": f"Contexto:\n{contexto}\nPregunta: {consulta}"},
  ]

@torch.no_grad()
def _generar_local(
    consulta,
    k=3,
    max_new_tokens=4096,
    contexto=None,
    intencion="consulta",
    historial="",
):
  modelo_llm.eval()

  prompt = tok.apply_chat_template(
      construirPrompts(consulta, k, contexto, intencion, historial),
      tokenize=False,
      add_generation_prompt=True,
  )

  enc = tok(prompt, return_tensors="pt").to(modelo_llm.device)

  out = modelo_llm.generate(
      **enc,
      max_new_tokens=max_new_tokens,
      do_sample=False,
      pad_token_id=tok.pad_token_id,
  )

  largo = enc["input_ids"].shape[1]
  return tok.decode(out[0][largo:], skip_special_tokens=True).strip()

def llamarConReintentos(funcion, *args, intentos = 4, espera_base = 1.0, **kwargs):
   """Manejo de errores temporales con 4 intentos y jitter, errores permanentes no generan reintentos (503, 504, 502, 249 y 500)"""
   for intento in range(1, intentos + 1):
      try:
         return funcion(*args, **kwargs)
      except Exception as e:
         codigo = getattr(e, "code", None)

         temporal = (
            codigo in (429,500,502,503,504) or isinstance(e, TimeoutError)
         )

         if not temporal or intento ==intentos:
            raise
         espera = espera_base*2**(intento -1) + random.uniform(0,0.5)
         print(f"Error {codigo}: reintento {intento} en {espera:.1f} s")
         time.sleep(espera)

def _generar_gemini(
    consulta,
    k=3,
    max_new_tokens=4096,
    contexto=None,
    intencion="consulta",
    historial="",
):
  """Respuesta de API de GEemini, estructura JSON y fuentes ccitas, tres intentos para corregir respuesta"""
  if contexto is None:
    contexto = contextoDeChunks(consulta, k)
  mensaje_usuario = f"Contexto:\n{contexto}\nPregunta: {consulta}"

  for intento in range(3):
    try:
      respuesta = llamarConReintentos(cliente_gemini.models.generate_content,
          model=MODELO_GEMINI,
          contents=mensaje_usuario,
          config=types.GenerateContentConfig(
              system_instruction=obtenerSistema(
                  intencion, historial
              ),  # <-- Pasa historial aquí
              temperature=0.0,
              max_output_tokens=max_new_tokens,
              response_mime_type="application/json",
              response_schema=RespuestaChillFinanceAI,
          ),
      )
      salida = RespuestaChillFinanceAI.model_validate_json(
          respuesta.text)

      if not validarReferencias(salida, contexto):
            mensaje_usuario += (
            "\nCorrige las fuentes de tu respuesta. "
            "Utiliza únicamente los archivos, secciones "
            "e identificadores presentes en el contexto."
        )

            continue
      
      return salida.model_dump()

    except ValidationError as e: 
       mensaje_usuario += ("Corrige la estructura JSON de tu respuesta." + str(e))
    #manejo de errores ante fallas de la API
    except (APIError, TimeoutError):
      return {
         "respuesta": ("El servicio no esta disponible en este momento,espera unos mins" ),
         "fuentes": [],
         "confianza": "baja",
         "se_abstuvo": False 
      }

  return {
      "respuesta": "No fue posible generar una respuesta válida. "
      "Por favor, intenta nuevamente.",
        "fuentes": [],
        "confianza": "baja",
        "se_abstuvo": False
  }

def generar(
    consulta,
    k=3,
    max_new_tokens=4096,
    proveedor=PROVEEDOR_LLM,
    contexto=None,
    intencion="consulta",
    historial: str = "",
):
  """Generar respuestas con un modelo local o gemini, ambos """
  if proveedor == "local":
    return _generar_local(
        consulta, k, max_new_tokens, contexto, intencion, historial
    )

  elif proveedor == "gemini":
    return _generar_gemini(
        consulta, k, max_new_tokens, contexto, intencion, historial
    )

  else:
    raise ValueError(f"Proveedor no soportado: {proveedor}")

"""Guardrail de validación de fuentes exiten con rag y no se aceptan referencias inexistentes"""
def validarReferencias(salida, contexto):
   for fuente in salida.fuentes:
      referencia = (
        "Archivo: " + fuente.archivo + "\n"
        + "ID del chunk: " + str(fuente.id_chunk) + "\n"
        + fuente.seccion + "\n"
    )

      if referencia not in contexto:
        return False
   return True