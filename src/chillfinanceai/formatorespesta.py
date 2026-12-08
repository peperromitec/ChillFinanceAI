from typing import Literal
from pydantic import BaseModel, Field


class Fuente(BaseModel):

    archivo: str = Field(description="Nombre del archivo citado")
    seccion: str = Field(description="Título de la sección consultada")
    id_chunk: int = Field(description="Identificador del chunk recuperado")


class RespuestaChillFinanceAI(BaseModel):

    respuesta: str = Field(description="Texto de respuesta para el usuario")
    fuentes: list[Fuente] = Field(description="Fuentes utilizadas en la respuesta")
    confianza: Literal["alta", "media", "baja"]
    se_abstuvo: bool #se abstuo de contestar, falto info?