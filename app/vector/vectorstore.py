import os
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from app.loaders.load_documents import load_text_documents

def build_vectorstore():
    embeddings = OpenAIEmbeddings()
    persist_dir = 'db'

    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        print("Cargando base de datos ----")
        vectorstore = Chroma(
            persist_directory= persist_dir,
            embedding_function= embeddings
        )
    else:
        print("Creando base de datos")

        chunks = load_text_documents()

        vectorstore = Chroma.from_documents(
            documents= chunks,
            embedding= embeddings,
            persist_directory= persist_dir
        )
        

    return vectorstore