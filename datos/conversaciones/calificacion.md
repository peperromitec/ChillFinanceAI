# Criterio humano
|Archivo                        |Calificacion OMAR|Calificacion CASSANDRA|
|-------------------------------|-----------------|----------------------| 
|chat_20261209_034120_a0ebaac7   |2|1|

|chat_20261209_034507_8e9552e9   |2|1|

|chat_20261209_034930_d63be504   |2|2|

|chat_20261209_035817_65c38266   |1|2|

|chat_20261209_040507_b3a4ddc7   |1|2|

|chat_20261209_040651_f489df8f   |0|0|

|chat_20261209_040943_ad291505   |1|1|

|chat_20261209_041507_4fb61a17   |0|0|

|chat_20261209_041859_b893d59b   |2|2|

|chat_20261209_042052_5c994b93   |2|1|

|chat_20261209_042138_e87ec9e0   |2|2|

|chat_20261209_042502_bde4cc2b   |2|1|

|chat_20261209_042634_dd53dc5f   |1|2|

|chat_20261209_042725_c4126722   |0|1|

|chat_20261209_042815_1f7ea65a   |1|0|

# Interpretación de resultados


| Métrica | Resultado | Interpretación |
| :--- | :--- | :--- |
| Acierto de recuperación (hit@k) |  | Falló en consultas multi-empresa o de seguimiento donde no recuperó una de las fichas (ej. FEMSA, Banorte, Walmart o AeroP) a pesar de existir en la base |

| Abstención correcta | 17 de 23 abstenciones (74 %) | Nunca alucinó cifras ni inventó datos fuera de contexto, pero en 6 casos se abstuvo innecesariamente por fallas del retriever al no traer el chunk correcto |

| Fidelidad promedio | 0.94 (aprox.) | Muy alta; el 100 % de las respuestas con datos numéricos citan exactamente el archivo y el `id_chunk` correspondiente sin mezclar empresas |

| Revisión humana | 1.23 de 2 (Eval 1: 1.27 / Eval 2: 1.20) | Las calificaciones parciales (1) y bajas (0) se deben a que el sistema pierde el hilo conversacional en comparaciones ("Indica al menos dos empresas...") y usa un mensaje genérico con error tipográfico cuando cae el puntaje de similitud |