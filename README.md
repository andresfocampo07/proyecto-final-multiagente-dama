# Asistente de gobierno de datos: agente único contra multiagente

Proyecto final del curso **Tendencias de IA Generativa** (MCD, Universidad Icesi).

El equipo de gobierno de datos de la Universidad trabaja con DAMA-DMBOK, pero las respuestas que necesita están repartidas entre el marco DAMA, las guías colombianas que lo adaptan (MinTIC, DANE), la normativa de datos personales y las políticas de Icesi. Este proyecto construye agentes de IA que consultan ese corpus y responden con citas. Luego compara un **agente único** (baseline) con una **arquitectura multiagente** en calidad, costo y latencia.

## Arquitectura

```
pregunta ──► A · agente único ─────────────────────────────► respuesta con citas
   │              └── buscar_en_corpus (hasta 4 pasos)
   │
   └──────► B · multiagente
                 Orquestador ──► divide por tipo de fuente (DAMA, MinTIC/DANE, normativa, Icesi)
                 Investigadores en paralelo ──► buscar_en_corpus
                 Redactor ◄──► Crítico (evaluador–optimizador)
                                    │
             Juez LLM (otra familia) + costo real de OpenRouter + latencia
```

El notebook corre con dos proveedores, cambiando una sola línea (`PROVEEDOR`) en la sección 0:

| Componente | `PROVEEDOR = "ollama"` (por defecto, gratis) | `PROVEEDOR = "openrouter"` (pago) |
|---|---|---|
| Agentes y orquestador | `qwen2.5:7b` local | `deepseek/deepseek-v4.1-flash` |
| Modelo fuerte (configuración C) | No aplica | `google/gemini-3.7-flash` |
| Juez | `gemma3:4b` (otra familia); si no está, `qwen3.5:4b` | `anthropic/claude-haiku-5.5` |
| Costo | Cero. El precio se **estima**: tokens × tarifa de DeepSeek V4.1 Flash | Real, reportado por OpenRouter (centavos) |
| Experimento | A y B, 1 repetición (unas 190 llamadas) | A a E, 2 repeticiones (unas 1.000 llamadas) |

En ambos casos:

| Componente | Elección |
|---|---|
| Corpus | 1.703 fragmentos en `corpus/fragmentos.jsonl` (capas A, B, C, D y F) |
| Búsqueda | Embeddings `bge-m3` en Ollama (local, sin costo) y similitud coseno con NumPy |
| Dataset | `datos/dataset_dama.csv`: 14 preguntas (6 simples, 6 compuestas, 2 fuera de alcance) con puntos clave |

## Instalación (Windows, PowerShell)

1. **Ollama.** Descarga los modelos y amplía la ventana de contexto. Por defecto Ollama la deja corta y recorta los prompts largos sin avisar:
   ```powershell
   ollama pull bge-m3
   ollama pull qwen2.5:7b
   ollama pull gemma3:4b      # juez de otra familia (opcional, 3,3 GB)
   [Environment]::SetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH", "8192", "User")
   ```
   Después **cierra Ollama por completo** (icono junto al reloj → Quit) y vuelve a abrirlo, para que tome la nueva ventana de contexto.
2. **Entorno de Python con uv.** El entorno se crea fuera de Google Drive:
   ```powershell
   cd "G:\Mi unidad\2-FORMACIÓN\MCD\Tendencias de IA\Final\proyecto_final"
   $env:UV_PROJECT_ENVIRONMENT = "$HOME\venvs\multiagente-dama"
   uv sync
   ```
3. **Solo con OpenRouter:** copia `env.ejemplo` como `.env` y pon tu clave en `OPENROUTER_API_KEY`. Con Ollama no hace falta.
4. Abre `multiagente_dama.ipynb` en VS Code, elige el kernel `multiagente-dama` y ejecuta todo.

La primera ejecución calcula los embeddings del corpus (unos minutos) y los guarda en `indice/`. Las siguientes solo los cargan. Para probar la búsqueda sola:

```powershell
uv run python src/buscador.py "¿Qué roles define DAMA para el gobierno de datos?"
```

## Experimento

| Configuración | Descripción |
|---|---|
| A · agente único | Baseline: un agente con la herramienta de búsqueda |
| B · multiagente barato | Todos los roles con DeepSeek |
| C · multiagente mixto | Orquestador, redactor y crítico con Gemini; investigadores con DeepSeek |
| D · multiagente optimizado | Menos subtareas, una ronda de crítico y resúmenes más cortos |
| E · router | Las preguntas simples van al agente único y las compuestas al equipo |

Con Ollama corren A y B con una repetición; C, D y E requieren `CORRER_OPCIONALES = True` (y C tiene sentido solo con un modelo más fuerte, en OpenRouter). Con OpenRouter corren las cinco con dos repeticiones, por centavos de dólar. El tope de seguridad es de USD 0,05 por tarea (real o estimado).

Los resultados quedan en `resultados/`: `resultados_experimento.csv`, `trazas.csv` y `resumen_configuraciones.csv`.

## Estructura

```
proyecto_final/
├── multiagente_dama.ipynb     notebook principal (demo y experimento)
├── src/buscador.py            herramienta de búsqueda semántica
├── corpus/
│   ├── fragmentos.jsonl       corpus fragmentado (1.703 fragmentos)
│   ├── corpus_manifest.csv    inventario de documentos, licencias y URL
│   └── 01_Fuentes_corpus_RAG_DAMA.md
├── datos/dataset_dama.csv     preguntas y puntos clave de evaluación
├── resultados/                salidas del experimento
├── pyproject.toml             dependencias (uv)
└── env.ejemplo               plantilla de la clave de OpenRouter
```

## Fuentes y licencias del corpus

`corpus/fragmentos.jsonl` contiene fragmentos de texto de documentos públicos de terceros, usados con fines académicos y no comerciales. Los derechos de cada documento pertenecen a sus autores y emisores: DAMA International, MinTIC, DANE, Congreso de la República, Superintendencia de Industria y Comercio, Universidad Nacional de Colombia, Universidad de la Costa, EDUCAUSE, UPME y Universidad Icesi.

- `corpus/corpus_manifest.csv` lista cada documento con su emisor, año, licencia y URL original. Consulta allí la fuente y los términos de uso de cada uno.
- Los diagramas de contexto de DAMA-DMBOK2 y la Rueda DAMA son de DAMA International y se usan bajo CC BY-ND 4.0, en transcripción literal.
- El proyecto **no** incluye el libro DAMA-DMBOK2 ni otros documentos con derechos reservados.

Si eres titular de alguno de estos documentos y prefieres que no esté en este repositorio, abre un *issue* y se retirará.

## Limitaciones

- La oficina no tiene el libro DAMA-DMBOK2. La capa A se basa en los 14 diagramas de contexto oficiales y la Rueda DAMA (CC BY-ND 4.0). El sistema responde según el marco DAMA tal como lo resumen esos diagramas y sus adaptaciones colombianas.
- El dataset tiene 14 preguntas, con puntos clave redactados por el autor y verificados contra el corpus. Sirve para comparar arquitecturas, no para estimar el desempeño en producción.
- La calidad la califica un juez LLM. Es una medida aproximada, aunque usa un modelo de otra familia y una rúbrica fija.

---
Andrés Ocampo · Oficina de Estrategia de Datos Institucionales · Universidad Icesi
