import os
import shutil
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from ragas import evaluate, EvaluationDataset
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

import pandas as pd

# ================================================================================
# PASO 0: CONFIGURACIÓN INICIAL Y CREDENCIALES
# ================================================================================

load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")

if API_KEY:
    print(f'[OK] API Key cargada correctamente (termina en ...{API_KEY[-6:]})')
else:
    print('[ERROR] GOOGLE_API_KEY no encontrada. Verifica el archivo .env')


# ================================================================================
# PASO 1: CARGAR LOS DOCUMENTOS PDF
# ================================================================================

# Listar los PDFs disponibles
pdf_dir = 'data'
pdf_files = sorted([f for f in os.listdir(pdf_dir) if f.endswith('.pdf')])

print(f'PDFs disponibles en "{pdf_dir}/" ({len(pdf_files)} archivos):')
for i, f in enumerate(pdf_files, 1):
    size_kb = os.path.getsize(os.path.join(pdf_dir, f)) // 1024
    print(f'  [{i}] {f}  ({size_kb} KB)')

# Cargar todos los PDFs
documents = []

for pdf_file in pdf_files:
    path = os.path.join(pdf_dir, pdf_file)
    loader = PyPDFLoader(path)
    pages = loader.load()
    documents.extend(pages)
    print(f'  {pdf_file}: {len(pages)} páginas cargadas')

print(f'\nTotal de páginas cargadas: {len(documents)}')


# ================================================================================
# PASO 2: SEGMENTAR LOS DOCUMENTOS EN FRAGMENTOS
# ================================================================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=['\n\n', '\n', '.', ' ']
)

chunks = text_splitter.split_documents(documents)

print(f'Documentos originales (páginas): {len(documents)}')
print(f'Fragmentos generados:            {len(chunks)}')
print(f'Factor de expansión:             {len(chunks)/len(documents):.1f}x')
print()
print('Ejemplo — Fragmento #' + str(len(chunks)) + ":")
print(f'  Fuente: {chunks[len(chunks)-1].metadata.get("source", "?")}')
page = chunks[len(chunks)-1].metadata.get('page', '?')
print(f'  Página: {page}')
print(f'  Longitud: {len(chunks[len(chunks)-1].page_content)} caracteres')
print(f'  Contenido:')
print(f'  {chunks[len(chunks)-1].page_content}')


# ================================================================================
# PASO 3: GENERAR LOS EMBEDDINGS
# ================================================================================

embeddings_model = GoogleGenerativeAIEmbeddings(
    model='gemini-embedding-001',
    google_api_key=API_KEY
)

# Generar el embedding de un fragmento de muestra
sample_text = chunks[len(chunks)-1].page_content
sample_vector = embeddings_model.embed_query(sample_text)

print('Texto de muestra:')
print(f'  {sample_text[:120]}...')
print()
print('Embedding generado:')
print(f'  Dimensiones del vector: {len(sample_vector)}')
print(f'  Rango de valores:       [{min(sample_vector):.4f},  {max(sample_vector):.4f}]')
print(f'  Primeros 8 valores:     {[round(v, 4) for v in sample_vector[:8]]}')


# ================================================================================
# PASO 4: INDEXAR EN LA BASE VECTORIAL (CHROMADB)
# ================================================================================

PERSIST_DIR = './chroma_db_cv_evaluation'

# Limpiar base de datos anterior para re-ejecutar el notebook limpiamente
if os.path.exists(PERSIST_DIR):
    shutil.rmtree(PERSIST_DIR)
    print(f'Base de datos anterior eliminada: {PERSIST_DIR}')

print(f'Indexando {len(chunks)} fragmentos en ChromaDB...')
print('(Esto puede tardar unos minutos — se generan embeddings para cada fragmento)')

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings_model,
    persist_directory=PERSIST_DIR,
    collection_name="mi_programas",
    collection_metadata={'hnsw:space': 'cosine'}
)

total = vector_store._collection.count()
print()
print('[OK] Base vectorial creada exitosamente!')
print(f'  Ubicación en disco:    {PERSIST_DIR}/')
print(f'  Fragmentos indexados:  {total}')
print(f'  Motor de búsqueda:     ChromaDB (similitud coseno)')
print(f'  Dimensión de vectores: 768')


# ================================================================================
# PASO 5: INICIALIZAR EL MODELO DE LENGUAJE
# ================================================================================

llm = ChatGoogleGenerativeAI(
        model='gemini-3.1-flash-lite-preview',
        #model='gemini-2.5-flash-lite',
        temperature=0.0,
        google_api_key=API_KEY
    )


# ================================================================================
# PASO 6: PIPELINE RAG (RECUPERACIÓN y GENERACIÓN)
# ================================================================================

def rag_pipeline(pregunta: str, k: int = 3, verbose: bool = False) -> dict:
    '''
    Pipeline RAG de extremo a extremo.

    Pasos:
      1. Recuperar k fragmentos relevantes del vector store
      2. Ensamblar el contexto
      3. Construir el prompt aumentado
      4. Generar respuesta con el LLM

    Args:
        pregunta: consulta del usuario en lenguaje natural
        k: número de fragmentos a recuperar (default 5)
        verbose: mostrar fragmentos recuperados

    Returns:
        dict con pregunta, fragmentos, contexto y respuesta
    '''
    # Paso 6.1: Recuperar fragmentos relevantes
    retriever_k = vector_store.as_retriever(
        search_type='similarity',
        search_kwargs={'k': k}
    )
    docs = retriever_k.invoke(pregunta)

    # Paso 6.2: Construir plantilla del prompt
    PROMPT_TEMPLATE = """Eres un evaluador experto de hojas de vida (CVs) especializado en perfiles de tecnologia, ingenieria y desarrollo de software.

    Tu tarea es analizar el contenido del CV proporcionado y responder preguntas del usuario utilizando exclusivamente la informacion contenida en el documento.

    INSTRUCCIONES:
    1. Responde de forma clara, precisa y profesional.
    2. No inventes informacion.
    3. Si la informacion no aparece en el CV, responde exactamente:
    "No encontre informacion sobre esto en el cv."
    4. Prioriza informacion relacionada con:
    - Formacion academica
    - Experiencia laboral
    - Tecnologias y herramientas
    - Habilidades tecnicas y blandas
    - Idiomas
    - Certificaciones y cursos
    - Proyectos
    6. Resume cuando sea necesario, pero conserva los datos relevantes.
    7. Usa lenguaje natural y profesional.
    8. Si existen fechas, cargos o tecnologias especificas, mencionarlas explicitamente.
    9. Evita repetir informacion innecesaria.
    10. Mantente fiel al contexto del CV.


    Contenido del CV:
    {context}

    Pregunta del usuario: {question}

    Respuesta:"""

    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    # Paso 6.3: Ensamblar el contexto
    contexto = '\n\n---\n\n'.join(
        f'[Fragmento {i+1} — Pág. {d.metadata.get("page","?")}]\n{d.page_content}'
        for i, d in enumerate(docs)
    )

    # Paso 6.4: Construir el prompt aumentado
    prompt = prompt_template.invoke({'context': contexto, 'question': pregunta})

    # Paso 6.5: Generar la respuesta con el LLM
    respuesta_llm = llm.invoke(prompt)
    if isinstance(respuesta_llm.content, list):
        texto = respuesta_llm.content[0].get('text', '')
    else:
        texto = respuesta_llm.content

    # Paso 6.6: Mostrar los fragmentos recuperados (opcional)
    if verbose:
        print(f'Fragmentos recuperados: {len(docs)}')
        for i, d in enumerate(docs, 1):
            fuente = os.path.basename(d.metadata.get('source', '?'))
            pagina = d.metadata.get('page', '?')
            print(f'  [{i}] {fuente} Pág.{pagina}: {d.page_content[:80]}...')

    return {
        'pregunta': pregunta,
        'fragmentos': docs,
        'contexto': contexto,
        'respuesta': texto,
        'tokens_contexto_aprox': len(contexto) // 4
    }

# ================================================================================
# PASO 7: PREPARACIÓN DEL DATASET DE LA EVALUACIÓN
# ================================================================================
muestras_evaluacion = [
    # TIPO A: Recuperación directa de información explícita en el CV
    {
        "user_input": "¿En qué universidad estudia Santiago?",
        "reference": "Universidad Tecnológica de Cundinamarca, desde junio de 2020 hasta octubre de 2025."
    },
    {
        "user_input": "¿Cuál es su puesto actual?",
        "reference": "Desarrollador Backend Junior en Grupo Empresarial NovaTech SAS desde junio de 2025."
    },
    
    # TIPO B: Búsqueda semántica con vocabulario diferente al CV
    {
        "user_input": "¿Qué entrenamientos adicionales ha completado?",
        "reference": "Desarrollo Backend con Spring Boot (Udemy, 2022) y Fundamentos de Cloud Computing y DevOps (Platzi, 2024)."
    },
    {
        "user_input": "¿Qué bases de datos maneja?",
        "reference": "PostgreSQL, MySQL, Firebase y MongoDB con diferentes niveles de profundidad."
    },
    
    # TIPO C: Síntesis de información distribuida en múltiples fragmentos
    {
        "user_input": "¿Cuáles son las principales habilidades técnicas de Santiago?",
        "reference": "Lenguajes: Java, JavaScript, C#, Python. Frameworks: Spring Boot, React, Node.js, Express. DevOps: Docker, Git, GitLab. Testing: Postman, Swagger."
    },
    {
        "user_input": "¿Qué prácticas de desarrollo aplica Santiago?",
        "reference": "Metodologías ágiles (Scrum), principios SOLID, arquitectura MVC, autenticación JWT, pruebas funcionales y documentación técnica con herramientas como StarUML."
    },
    
    # TIPO D: Validación de no alucinación - Información no presente en el CV
    {
        "user_input": "¿Cuál es el salario de Santiago?",
        "reference": "No encontre informacion sobre esto en el cv."
    },
    {
        "user_input": "¿Cuáles son sus certificaciones internacionales?",
        "reference": "No encontre informacion sobre esto en el cv."
    }
]
# Ejecutar el pipeline RAG para cada muestra
registros = []

print("Ejecutando pipeline RAG para cada muestra...\n")

for muestra in muestras_evaluacion:
    pregunta = muestra["user_input"]
    resultado = rag_pipeline(pregunta, k=3)

    registros.append({
        "user_input":         pregunta,
        "retrieved_contexts": [doc.page_content for doc in resultado["fragmentos"]],
        "response":           resultado["respuesta"],
        "reference":          muestra["reference"]
    })

    print(f"[OK] {pregunta[:55]}")
    print(f"     -> {resultado['respuesta']}\n")

print(f"Dataset de evaluacion listo: {len(registros)} muestras")


# ================================================================================
# PASO 8: EVALUACIÓN CON RAGAS
# ================================================================================

# RAGAs necesita el mismo LLM y embeddings como el juez
llm_juez        = LangchainLLMWrapper(llm)
embeddings_juez = LangchainEmbeddingsWrapper(embeddings_model)

# Construir el dataset en formato RAGAs
dataset = EvaluationDataset.from_list(registros)

print("Evaluando con RAGAs (consume tokens adicionales)...\n")

resultados = evaluate(
    dataset=dataset,
    metrics=[
        faithfulness,        # La respuesta solo usa informacion del contexto
        answer_relevancy,    # La respuesta es pertinente a la pregunta
        context_precision,   # Los fragmentos recuperados son utiles
    ],
    llm=llm_juez,
    embeddings=embeddings_juez,
)


# ================================================================================
# PASO 9: PRESENTACIÓN DE LOS RESULTADOS
# ================================================================================

# Mostrar los resultados
df = resultados.to_pandas()

print("=" * 65)
print("RESULTADOS DE EVALUACION RAGAs")
print("=" * 65)

cols_score = ["faithfulness", "answer_relevancy", "context_precision"]
cols_mostrar = ["user_input"] + [c for c in cols_score if c in df.columns]
print(df[cols_mostrar].to_string(index=False))

print("\nPromedios globales:")
for col in cols_score:
    if col in df.columns:
        print(f"  {col:<25} {df[col].mean():.4f}")