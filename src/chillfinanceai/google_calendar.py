from datetime import date, timedelta
from pathlib import Path
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

SCOPES = ["https://www.googleapis.com/auth/calendar"]

# Apunta directamente a src/chillfinanceai/ donde viven este archivo y credentials.json
BASE_DIR = Path(__file__).resolve().parent
CREDENTIALS_PATH = BASE_DIR / "credentials.json"
TOKEN_PATH = BASE_DIR / "token.json"


def conectar_calendar():
    creds = None

    if TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not CREDENTIALS_PATH.exists():
                raise FileNotFoundError(
                    f"No se encontró credentials.json en: {CREDENTIALS_PATH}"
                )

            flow = InstalledAppFlow.from_client_secrets_file(
                str(CREDENTIALS_PATH),
                SCOPES
            )
            creds = flow.run_local_server(port=0)

        with open(TOKEN_PATH, "w", encoding="utf-8") as token:
            token.write(creds.to_json())

    return build("calendar", "v3", credentials=creds)


def crear_evento(
    service,
    titulo: str,
    fecha: str,
    descripcion: str,
    minutos_recordatorio: int = 480
) -> str:
    fecha_inicio = date.fromisoformat(fecha)
    fecha_fin = fecha_inicio + timedelta(days=1)

    evento = {
        "summary": titulo,
        "description": descripcion.strip(),
        "start": {"date": fecha_inicio.isoformat()},
        "end": {"date": fecha_fin.isoformat()},
        "reminders": {
            "useDefault": False,
            "overrides": [
                {"method": "popup", "minutes": minutos_recordatorio},
            ],
        },
    }

    resultado = service.events().insert(
        calendarId="primary",
        body=evento
    ).execute()

    return resultado.get("htmlLink", "")


def agregar_plan_inversion(resultado: dict) -> list[str]:
    service = conectar_calendar()
    enlaces = []

    for inversion in resultado.get("recomendaciones", []):
        instrumento = inversion.get("instrumento", "Instrumento")
        monto = inversion.get("monto", 0)
        riesgo = inversion.get("nivel_riesgo", "N/A")
        justificacion = inversion.get("justificacion", "")

        # 1. Evento de inversión
        fecha_inv = inversion.get("fecha_inversion")
        if fecha_inv:
            descripcion_inv = (
                f"Monto: ${monto:,.2f} MXN\n"
                f"Riesgo: {riesgo}\n\n"
                f"{justificacion}"
            )
            enlace = crear_evento(
                service,
                f"Invertir en {instrumento}",
                fecha_inv,
                descripcion_inv,
            )
            enlaces.append(enlace)

        # 2. Evento de vencimiento (solo si existe fecha_vencimiento)
        fecha_venc = inversion.get("fecha_vencimiento")
        if fecha_venc:
            descripcion_venc = (
                f"Revisar vencimiento de inversión.\n\n"
                f"Monto inicial: ${monto:,.2f} MXN"
            )
            enlace = crear_evento(
                service,
                f"Vencimiento de {instrumento}",
                fecha_venc,
                descripcion_venc,
            )
            enlaces.append(enlace)

    return enlaces