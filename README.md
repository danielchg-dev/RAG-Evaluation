# RAG-Evaluation
Evaluación de un pipeline RAG con RAGAS: configuración experimental, preguntas que cubren recuperación, semántica, multi-chunk y alucinaciones, y resultados con métricas (faithfulness, answer relevancy, context precision) más análisis.

# Evaluador de Hojas de Vida con RAG — Sistema de Evaluación

Asistente experto en análisis de hojas de vida (CVs) basado en **Retrieval Augmented Generation (RAG)**.
El sistema responde preguntas sobre el perfil profesional y académico del candidato utilizando **exclusivamente** el PDF del CV cargado en el proyecto, y mide la calidad de las respuestas con el framework **RAGAs**.

> **Nota:** La hoja de vida utilizada como documento fuente es completamente ficticia. Fue creada con fines académicos con el perfil inventado de Santiago Andrés Rojas Martínez. No corresponde a ninguna persona real.

---

## 🧠 Arquitectura del Sistema RAG

```
📄 PDFs en /data/
       │
       ▼
  ✂️  PASO 1 — Carga de documentos (PyPDFLoader)
       │
       ▼
  🧩  PASO 2 — División en chunks (RecursiveCharacterTextSplitter)
       │           chunk_size=500 | overlap=50
       ▼
  🔢  PASO 3 — Generación de embeddings (gemini-embedding-001 · 3072 dim)
       │
       ▼
  🗄️  PASO 4 — Base vectorial local (ChromaDB en /chroma_db_cv_evaluation)
       │           similitud coseno
       ▼
  ❓  Pregunta de evaluación
       │
       ▼
  🔍  PASO 5 — Búsqueda vectorial → k=3 fragmentos más relevantes
       │
       ▼
  📝  PASO 6 — Prompt aumentado (contexto + pregunta)
       │
       ▼
  🤖  PASO 7 — LLM genera respuesta (gemini-3.1-flash-lite-preview, temp=0.0)
       │
       ▼
  📊  PASO 8 — Evaluación automática con RAGAs
       │
       ▼
  📋  PASO 9 — Presentación de resultados
```

### Flujo resumido

1. **PDF → chunks**: el CV se divide en fragmentos de ~500 caracteres con 50 de solapamiento. El overlap conserva contexto entre fragmentos adyacentes, evitando que se pierda información justo en el corte.
2. **Chunks → embeddings**: cada fragmento se convierte en un vector de 3072 dimensiones con `gemini-embedding-001`. Más dimensiones significa mayor capacidad para capturar matices semánticos.
3. **Embeddings → ChromaDB**: los vectores se persisten en disco (`chroma_db_cv_evaluation/`) usando similitud coseno, que compara la dirección de los vectores (significado semántico) en lugar de su distancia euclidiana.
4. **Consulta → recuperación**: la pregunta se vectoriza y se buscan los 3 fragmentos más similares. k=3 ofrece suficiente contexto sin sobrecargar el prompt con información irrelevante.
5. **Prompt aumentado → respuesta**: los fragmentos se inyectan en el prompt y el LLM responde basándose solo en ellos. Temperature=0.0 asegura respuestas determinísticas y precisas.
6. **RAGAs → métricas**: se evalúan `faithfulness`, `answer_relevancy` y `context_precision` para cada respuesta.

---

## 🛠️ Requisitos Previos

- Python 3.10 o superior
- Una **API Key de Google AI Studio (Gemini)** → [aistudio.google.com](https://aistudio.google.com/)

---

## 🚀 Configuración del Entorno

### 1. Clonar el repositorio

```bash
git clone https://github.com/RodriKonrad/proyecto-IA.git proyecto-IA
cd proyecto-IA
```

### 2. Crear y activar el entorno virtual

**Windows:**
```bash
python -m venv venv
.\venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 4. Configurar la API Key

Crea un archivo `.env` en la raíz del proyecto:

```
GOOGLE_API_KEY=tu_api_key_aqui
```

La API key se carga automáticamente con `python-dotenv`. Esto evita escribir la clave directamente en el código y que quede expuesta en el repositorio.

### 5. Agregar el CV en PDF

Coloca el archivo PDF en la carpeta `data/`:

```
proyecto-IA/
└── data/
    └── SantiagoRojas_CV-Ficticia_2026.pdf   ← CV ficticio de prueba
```

> **Importante:** El sistema carga automáticamente todos los PDFs de esta carpeta.
> La base vectorial se genera la primera vez y se re-crea en cada ejecución (se limpia al inicio).

---

## 💻 Ejecución

```bash
python app.py
```

Al iniciar, el sistema:
1. Carga la API key desde el archivo `.env`
2. Lista y carga todos los PDFs de `/data`
3. Fragmenta el contenido con `RecursiveCharacterTextSplitter` y muestra estadísticas
4. Genera embeddings e indexa en ChromaDB (borra la base anterior si existe)
5. Ejecuta el pipeline RAG para cada una de las 8 preguntas de evaluación
6. Corre la evaluación RAGAs y presenta los resultados en consola

---

## 📊 Métricas de Evaluación RAGAs

| Métrica | Qué mide | Rango |
|---|---|---|
| `faithfulness` | Si la respuesta usa solo información del contexto recuperado (no alucina) | 0 – 1 |
| `answer_relevancy` | Si la respuesta es pertinente a la pregunta formulada | 0 – 1 |
| `context_precision` | Si los fragmentos recuperados son útiles para responder | 0 – 1 |

### Interpretación de scores

| Score | Interpretación |
|---|---|
| > 0.9 | Excelente |
| 0.7 – 0.9 | Bueno |
| 0.5 – 0.7 | Aceptable |
| < 0.5 | Malo |

### ¿Por qué aparecen valores NaN?

Los valores `NaN` en los resultados **no indican fallo del pipeline**. Ocurren porque RAGAs lanza múltiples evaluaciones en paralelo (hasta 24 llamadas al LLM para 8 preguntas y 3 métricas), lo que supera rápidamente el límite de requests por minuto de la **cuenta gratuita de Google Gemini**. Cuando el tiempo de espera se agota (`TimeoutError`), RAGAs no puede completar el cálculo y deja la celda en `NaN`.

Para obtener resultados completos se necesita:
- Una API key de pago sin límite de tasa, o
- Ejecutar la evaluación con mayor espaciado entre requests (añadir `time.sleep()` entre muestras)

---

## 🔍 Tipos de preguntas de evaluación

El dataset de evaluación cubre 4 tipos obligatorios:

| Tipo | Propósito |
|---|---|
| A — Textual | La respuesta está literalmente en el documento |
| B — Semántica | Vocabulario diferente al del CV (prueba los embeddings) |
| C — Multi-chunk | Requiere combinar información de varios fragmentos |
| D — Sin respuesta | El sistema no debería tener la respuesta (detecta alucinaciones) |

---

## 📋 Resultados obtenidos

| Pregunta | Faithfulness | Ans. Relevancy | Ctx. Precision |
|---|---|---|---|
| ¿En qué universidad estudia Santiago? | 1.0000 | 0.8309 | 1.0000 |
| ¿Cuál es su puesto actual? | 1.0000 | 0.8297 | 0.0000 |
| ¿Qué entrenamientos adicionales ha completado? | 1.0000 | 0.8295 | NaN |
| ¿Qué bases de datos maneja? | 1.0000 | 0.7961 | 1.0000 |
| ¿Cuáles son las principales habilidades técnicas? | 1.0000 | 0.7824 | NaN |
| ¿Qué prácticas de desarrollo aplica Santiago? | 0.8182 | 0.8227 | 0.0000 |
| ¿Cuál es el salario de Santiago? | 1.0000 | 0.0000 | 0.8042 |
| ¿Cuáles son sus certificaciones internacionales? | 1.0000 | 0.0000 | 1.0000 |
| **PROMEDIO GLOBAL** | **0.9773** | **0.6114** | **0.6340** |

> El promedio bajo de `answer_relevancy` se debe a las preguntas tipo D: cuando el sistema responde "No encontré información", RAGAs lo penaliza aunque esa sea la respuesta correcta.

---

## ➕ Cambiar el CV analizado

1. Reemplaza el PDF en `data/`
2. Actualiza las preguntas y referencias en `muestras_evaluacion` dentro de `app.py`
3. Ejecuta nuevamente: `python app.py` (la base vectorial se re-crea automáticamente)

---

## 🗒️ Estructura del proyecto

```
proyecto-IA/
├── app.py                        ← Script principal (pipeline RAG + evaluación)
├── requirements.txt
├── .env                          ← API key (NO subir al repo, está en .gitignore)
├── .env.example
├── .gitignore
│
├── data/                         ← PDF del CV (cargado automáticamente)
│   └── SantiagoRojas_CV-Ficticia_2026.pdf
│
└── chroma_db_cv_evaluation/      ← Base vectorial (generada automáticamente)
```

---

## ✅ Ejemplo de salida en consola

```
[OK] API Key cargada correctamente (termina en ...frK_rk)

PDFs disponibles en "data/" (1 archivos):
  [1] SantiagoRojas_CV-Ficticia_2026.pdf  (81 KB)
  SantiagoRojas_CV-Ficticia_2026.pdf: 2 páginas cargadas

Total de páginas cargadas: 2
Fragmentos generados: 16
Factor de expansión: 8.0x

[OK] Base vectorial creada exitosamente!
  Fragmentos indexados: 16

Ejecutando pipeline RAG para cada muestra...

[OK] ¿En qué universidad estudia Santiago?
     -> Santiago estudia en la Universidad Tecnológica de Cundinamarca.

=================================================================
RESULTADOS DE EVALUACION RAGAs
=================================================================
                                    user_input  faithfulness  answer_relevancy  context_precision
           ¿En qué universidad estudia Santiago?      1.0000            0.8309             1.0000

Promedios globales:
  faithfulness              0.9773
  answer_relevancy          0.6114
  context_precision         0.6340
```