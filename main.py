from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
import fitz  # PyMuPDF
from pdf2image import convert_from_bytes
import pytesseract
import cv2
from pyzbar import pyzbar
import io
from PIL import Image
import os
from typing import List, Dict
import numpy as np

app = FastAPI(title="Validation API for Documents")

# 1. RAG setup - load your knowledge base once at startup
embeddings = OllamaEmbeddings(model="nomic-embed-text")  # or whatever you have
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

# Pre-ingest rules (run this once or on startup if folder changes)
def ingest_rules():
    rules_dir = "knowledge_base"  # make this folder with acta_nacimiento.md etc.
    for file in os.listdir(rules_dir):
        if file.endswith(".md"):
            with open(os.path.join(rules_dir, file), "r") as f:
                text = f.read()
                vectorstore.add_texts([text], metadatas=[{"doc_type": file.replace(".md", "")}])

# Call ingest_rules() on first run
ingest_rules()

class ValidationResponse(BaseModel):
    is_valid: bool
    confidence: float
    extracted_fields: Dict
    issues: List[str]
    qr_detected: bool

@app.post("/validate", response_model=ValidationResponse)
async def validate_document(
    file: UploadFile = File(...),
    document_type: str = Form(...)
):
    if document_type not in ["birth_certificate", "other_type"]:  # add yours
        raise HTTPException(400, "Unsupported type, dummy")

    # Read file
    content = await file.read()

    # 2. Process file (PDF or image)
    images = []
    if file.filename.endswith(".pdf"):
        images = convert_from_bytes(content)
        doc = fitz.open(stream=content, filetype="pdf")
        text = "".join([page.get_text() for page in doc])
    else:
        images = [Image.open(io.BytesIO(content))]
        text = ""

    # OCR fallback
    ocr_text = text or "\n".join([pytesseract.image_to_string(img) for img in images])

    # 3. QR check (Mexican Acta magic)
    qr_detected = False
    qr_data = ""
    for img in images:
        cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        decoded = pyzbar.decode(cv_img)
        if decoded:
            qr_detected = True
            qr_data = decoded[0].data.decode("utf-8")
            break  # usually one QR

    # 4. RAG: retrieve rules for this type
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3, "filter": {"doc_type": document_type}})
    rules = "\n".join([doc.page_content for doc in retriever.invoke(document_type)])

    # 5. LLM validation (vision optional - pass first image if you use vision model)
    llm = ChatOllama(model="llama3.2-vision", temperature=0)  # or Groq
    prompt = ChatPromptTemplate.from_template("""
        You are a strict Mexican civil registry validator.
        Document type: {doc_type}
        Extracted text: {text}
        QR detected: {qr} | Data: {qr_data}
        Validation rules: {rules}

        Return ONLY valid JSON with: is_valid (bool), confidence (0-1), extracted_fields (dict), issues (list).
        Legit only if ALL required fields present, dates make sense, QR present for Actas, no red flags.
    """)

    response = llm.invoke(prompt.format(
        doc_type=document_type,
        text=ocr_text[:4000],  # truncate if needed
        qr=qr_detected,
        qr_data=qr_data,
        rules=rules
    ))

    # Parse structured output (use .with_structured_output in LangChain 0.2+ for cleaner)
    result = response.content  # or json.loads if you enforce schema

    return ValidationResponse(
        is_valid=result.get("is_valid", False),
        confidence=result.get("confidence", 0.5),
        extracted_fields=result.get("extracted_fields", {}),
        issues=result.get("issues", []),
        qr_detected=qr_detected
    )