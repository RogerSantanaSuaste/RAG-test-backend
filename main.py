from fastapi import FastAPI, UploadFile, File, Form
from fastapi import HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import io
import os
from dotenv import load_dotenv
from typing import List, Dict
import utilities
from openai import OpenAI, OpenAIError, RateLimitError
import json

try:
    from langchain_openai import OpenAIEmbeddings
    from langchain_community.vectorstores import Chroma
    LANGCHAIN_AVAILABLE = True
    LANGCHAIN_IMPORT_ERROR = ""
except Exception as exc:
    OpenAIEmbeddings = None
    Chroma = None
    LANGCHAIN_AVAILABLE = False
    LANGCHAIN_IMPORT_ERROR = str(exc)

load_dotenv()  # Carga variables de entorno desde .env

app = FastAPI(title="Validation API for Documents")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



# 1. RAG setup - load your knowledge base once at startup
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def _build_vectorstore():
    if not LANGCHAIN_AVAILABLE:
        return None

    try:
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        return Chroma(
            persist_directory="./chroma_db",
            embedding_function=embeddings
        )
    except Exception:
        return None


vectorstore = None
_vectorstore_init_attempted = False


def get_vectorstore():
    global vectorstore
    global _vectorstore_init_attempted

    if _vectorstore_init_attempted:
        return vectorstore

    _vectorstore_init_attempted = True
    vectorstore = _build_vectorstore()
    return vectorstore

def safe_parse_json(text):
    try:
        return json.loads(text)
    except:
        return {
            "is_valid": False,
            "confidence": 0,
            "extracted_fields": {},
            "issues": ["LLM no retorno un JSON válido, revisar formato y reglas."],
        }

def call_llm(prompt: str):
    try:
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are a strict document validator. Only output JSON. Follow instructions carefully."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0,
        )
        return response.choices[0].message.content
    except RateLimitError as exc:
        raise HTTPException(
            status_code=503,
            detail="OpenAI quota exceeded. Revisa tu plan/facturacion o usa un proveedor local para embeddings/chat."
        ) from exc
    except OpenAIError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"OpenAI request failed: {str(exc)}"
        ) from exc


def _load_local_knowledge() -> List[Dict[str, str]]:
    docs: List[Dict[str, str]] = []
    rules_dir = "knowledge_base"
    if not os.path.isdir(rules_dir):
        return docs

    for file_name in os.listdir(rules_dir):
        if not file_name.endswith(".md"):
            continue
        path = os.path.join(rules_dir, file_name)
        try:
            with open(path, "r", encoding="utf-8") as f:
                docs.append({"name": file_name.replace(".md", ""), "text": f.read()})
        except OSError:
            continue

    return docs


LOCAL_KB_DOCS = _load_local_knowledge()


def _retrieve_local_context(query: str, k: int = 3) -> List[str]:
    if not LOCAL_KB_DOCS:
        return []

    q = query.lower().strip()
    tokens = [t for t in q.split() if t]
    scored_docs = []

    for doc in LOCAL_KB_DOCS:
        searchable = (doc["name"] + "\n" + doc["text"]).lower()
        score = sum(1 for token in tokens if token in searchable)
        if q and q in searchable:
            score += 2
        scored_docs.append((score, doc["text"]))

    scored_docs.sort(key=lambda item: item[0], reverse=True)
    selected = [text for score, text in scored_docs if score > 0][:k]
    if selected:
        return selected

    return [doc["text"] for doc in LOCAL_KB_DOCS[:k]]


def retrieve_context(query: str, k: int = 3) -> tuple[str, str]:
    vs = get_vectorstore()
    if vs is None:
        local_docs = _retrieve_local_context(query, k=k)
        return "\n".join(local_docs), "local_fallback"

    try:
        retriever = vs.as_retriever(search_kwargs={"k": k})
        docs = retriever.invoke(query)
        return "\n".join([doc.page_content for doc in docs]), "vectorstore"
    except Exception:
        local_docs = _retrieve_local_context(query, k=k)
        return "\n".join(local_docs), "local_fallback"

# Pre-ingest rules (run this once or on startup if folder changes)
def ingest_rules():
    vs = get_vectorstore()
    if vs is None:
        return

    rules_dir = "knowledge_base"  # make this folder with acta_nacimiento.md etc.
    for file in os.listdir(rules_dir):
        if file.endswith(".md"):
            with open(os.path.join(rules_dir, file), "r", encoding="utf-8") as f:
                text = f.read()
                vs.add_texts([text], metadatas=[{"doc_type": file.replace(".md", "")}])


class ValidationResponse(BaseModel):
    is_valid: bool
    confidence: float
    extracted_fields: Dict
    issues: List[str]
    qr_detected: bool

class ValidationSummary(BaseModel):
    tramite_id: str
    results: List[ValidationResponse]

# Lógica utilizada en el endpoint validate_document
async def validate_document_logic(file: UploadFile, document_type: str):
    try:
        import fitz  # PyMuPDF
        from pdf2image import convert_from_bytes
        from pdf2image.exceptions import PDFInfoNotInstalledError
        import pytesseract
        import cv2
        from pyzbar import pyzbar
        import numpy as np
        from PIL import Image
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Document validation dependencies are not available: {str(exc)}"
        ) from exc

    content = await file.read()
    images = []
    text = ""
    if file.filename.endswith(".pdf"):
        try:
            images = convert_from_bytes(content)
        except PDFInfoNotInstalledError:
            # Fallback when Poppler is not installed on the host.
            images = []
        except Exception:
            images = []

        doc = fitz.open(stream=content, filetype="pdf")
        text = "".join([page.get_text() for page in doc])

        if not images:
            for page in doc:
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                page_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                images.append(page_img)

        if not images and not text.strip():
            raise HTTPException(
                status_code=503,
                detail="No fue posible procesar el PDF. Instala Poppler o verifica que el archivo no este corrupto."
            )
    else:
        images = [Image.open(io.BytesIO(content))]
        
    ocr_text = text or "\n".join([pytesseract.image_to_string(img) for img in images])
    
    # QR
    qr_detected = False
    qr_data = ""
    for img in images:
        cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        decoded = pyzbar.decode(cv_img)
        if decoded:
            qr_detected = True
            qr_data = decoded[0].data.decode("utf-8")
            break
        
    # RAG
    rules, _ = retrieve_context(document_type, k=3)
    prompt = f"""
Eres un validador estricto de documentos mexicanos.

TIPO: {document_type}

TEXTO OCR:
{text}

QR: {qr_detected}
DATA QR: {qr_data}

REGLAS:
{rules}

Responde SOLO JSON válido:
Es decir, sin comillas alrededor de claves o valores, sin comentarios, sin texto adicional. SOLO JSON con esta estructura:

{{
  "is_valid": boolean,
  "confidence": number (0-1),
  "extracted_fields": {{
    "nombre": "",
    "curp": "",
    "fecha_nacimiento": ""
  }},
  "issues": []
}}

REGLAS:
- INE debe tener nombre, foto, clave de elector
- CURP debe coincidir formato oficial
- Acta debe tener QR válido
- Si falta algo → is_valid = false
"""
    # LLM
    raw_response = call_llm(prompt)
    

    

    # Parse structured output (use .with_structured_output in LangChain 0.2+ for cleaner)
    result = safe_parse_json(raw_response) # or json.loads if you enforce schema
    # Return structured result
    return ValidationResponse(
        is_valid=result.get("is_valid", False),
        confidence=result.get("confidence", 0.5),
        extracted_fields=result.get("extracted_fields", {}),
        issues=result.get("issues", []),
        qr_detected=qr_detected
    )

@app.get("/ingest-rules")
async def ingest_rules():
    # Implementation for ingesting validation rules
    pass

@app.post("/validate", response_model=ValidationResponse)
async def validate_document(
    file: UploadFile = File(...),
    document_type: str = Form(...)
):
    return await validate_document_logic(file, document_type)
    
    
@app.get("/health")
def health_check():
    return {"status": "ok"}

# Recieves multiple documents in one request, validates them and returns a summary of results.
@app.post("/validate-documents")
async def validate_multiple_documents(
    tramite_id: str = Form(...),
    files: List[UploadFile] = File(...)
):
    validation_response_list = []
    # Map de los documentos a validar
    for file in files:
        # De momento solo recibirá identificación oficial.
        # EN ESTE LUGAR DEBERÁ IR LOGICA QUE PERMITA DETERMINAR QUE TIPO DE DOCUMENTO ES CADA ARCHIVO, PARA ASÍ APLICAR LAS REGLAS CORRESPONDIENTES.
        tipo_documento = "ine" # Plaecholder, aquí se debe llamar a la función que determina el tipo de documento basado en el nombre del archivo o su contenido.
        
        # Lógica de validación similar a la del endpoint /validate, pero adaptada para cada tipo de documento.
        # Se debe almacenar el resultado de cada validación para luego generar un resumen.
        # Por ejemplo, se podría crear una lista de resultados y al final retornar un resumen con
        # el estado de cada documento, los campos extraídos, las issues detectadas, etc.
        # Aquí se debe llamar a la función validate_document_logic o una versión adaptada para manejar
        # múltiples documentos y tipos.
        validation_response_list.append(await validate_document_logic(file, tipo_documento))
    # Generar resumen de validación
    return ValidationSummary(
        tramite_id=tramite_id,
        results=validation_response_list
    )
    
@app.post("/ask")
def ask_question(question: str):
    context, source = retrieve_context(question)

    answer = call_llm(f"""
    Contexto:
    {context}

    Pregunta:
    {question}
    """)

    return {"answer": answer, "context_source": source}

@app.post("/ask-tramite")
async def ask_tramite(tramite_id: str, question: str):
    context, source = retrieve_context(tramite_id)

    response = call_llm(f"""
    Contexto:
    {context}

    Pregunta:
    {question}

    Responde claro y corto.
    """)

    return {"answer": response, "context_source": source}

class ChatRequest(BaseModel):
    question: str

@app.post("/chat")
def chat(req: ChatRequest):
    question = req.question
    context, source = retrieve_context(question)

    answer = call_llm(f"""
    Eres un asistente de trámites mexicanos.

    CONTEXTO:
    {context}

    PREGUNTA:
    {question}

    Responde claro, corto y útil.
    En caso de que la pregunta no esté relacionada con trámites o documentos mexicanos, responde "No puedo ayudar con eso."
    Estos son los documentos que tengo en mi base de conocimiento:
    """)

    return {"answer": answer, "context_source": source}