
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from google import genai
from google.genai import types
import time
from google.genai.errors import APIError
from .rag import contextoDeChunks


PROVEEDOR_LLM = "gemini"
#rgenerar respuestas ademas rag 
SISTEMA = (
    "Eres ChillFinanceAI, un asistente de análisis financiero. "
    "Tu objetivo es ayudar a los usuarios a comprender "
    "información financiera y tomar decisiones informadas. "
    "Responde en español de manera clara, amable y precisa. "
    "No inventes cifras ni información financiera. "
    "Si no cuentas con información suficiente, indícalo. "
    "Reconoce las limitaciones de tus respuestas. "
    "No garantices rendimientos ni resultados de inversión."
)

INSTRUCCIONES = {
    "consulta": (
        "Responde utilizando únicamente la información "
        "financiera proporcionada en el contexto. "
        "Si no encuentras la información solicitada, indícalo."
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

def obtenerSistema(intencion: str):
    return SISTEMA + "\n\n" + INSTRUCCIONES.get(intencion, "")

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
def construirPrompts(consulta, k=3, contexto=None, intencion="consulta"):

    if contexto is None:
        contexto = contextoDeChunks(consulta, k)

    return [
        {
            "role": "system",
            "content": obtenerSistema(intencion)
        },
        {
            "role": "user",
            "content": f"Contexto:\n{contexto}\nPregunta: {consulta}"
        }
    ]

@torch.no_grad()
def _generar_local(consulta, k=3, max_new_tokens=256, contexto=None, intencion="consulta"):
    modelo_llm.eval()

    prompt = tok.apply_chat_template(
        construirPrompts(consulta, k, contexto, intencion),
        tokenize=False,
        add_generation_prompt=True
    )

    enc = tok(prompt, return_tensors="pt").to(modelo_llm.device)

    out = modelo_llm.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.pad_token_id
    )

    largo = enc["input_ids"].shape[1]
    return tok.decode(out[0][largo:], skip_special_tokens=True).strip()

def _generar_gemini(consulta, k=3, max_new_tokens=256, contexto=None, intencion = "consulta"):
    if contexto is None:
        contexto = contextoDeChunks(consulta, k)
    mensaje_usuario = f"Contexto:\n{contexto}\nPregunta: {consulta}"

    for intento in range(3):
        try:
            respuesta = cliente_gemini.models.generate_content(
                model=MODELO_GEMINI,
                contents=mensaje_usuario,
                config=types.GenerateContentConfig(
                    system_instruction=obtenerSistema(intencion),
                    temperature=0.0,
                    max_output_tokens=max_new_tokens
                )
            )

            return respuesta.text.strip()

        except APIError as e:
            if e.code == 503:
                print(f"Gemini saturado. Intento {intento + 1}/3")

                if intento < 2:
                    time.sleep(2 ** (intento + 1))
            else:
                raise

    return (
        "El servicio está temporalmente saturado. "
        "Por favor, intenta nuevamente en unos momentos."
    )

def generar(
    consulta,
    k=3,
    max_new_tokens=256,
    proveedor=PROVEEDOR_LLM,
    contexto=None,
    intencion = "consulta"
):
    if proveedor == "local":
        return _generar_local(
            consulta, k, max_new_tokens, contexto, intencion
        )

    elif proveedor == "gemini":
        return _generar_gemini(
            consulta, k, max_new_tokens, contexto, intencion
        )

    else:
        raise ValueError(f"Proveedor no soportado: {proveedor}")
