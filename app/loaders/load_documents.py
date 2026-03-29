import os
from dotenv import load_dotenv

from langchain_community.document_loaders import (TextLoader, PyPDFLoader)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()

DATA_PATH = "data"

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 100
)



def load_text_documents():
    all_chunks = []

    for root, dir, files in os.walk(DATA_PATH):
        for file in files:
            path = os.path.join(root,file)

            if file.endswith(".txt"):
                print(f"Cargando documento: {path}")
                loader = TextLoader(path, encoding="utf-8")
            
            elif file.endswith(".pdf"):
                print(f"Cargando documento: {path}")
                loader = PyPDFLoader(path)

            else:
                continue
                
            print(f"Dividiendo documento: {path}")
            chunks = loader.load_and_split(text_splitter=splitter)
            all_chunks.extend(chunks)
            print(f"Documento cargado y dividido: {path} - Total chunks: {len(chunks)}")

    #for i, chunk in enumerate(chunks):
     #   print(f"\n--- Chunk {i} ---")
      #  print(chunk.page_content)
       # print(chunk.metadata)

    return all_chunks