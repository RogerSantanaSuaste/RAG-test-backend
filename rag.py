import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from app.vector.vectorstore import build_vectorstore


load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

vectorstore = build_vectorstore()
retriever = vectorstore.as_retriever(
    search_kwargs={"k":5}
)

llm = ChatOpenAI(model="gpt-4o-mini")

prompt = ChatPromptTemplate.from_template(
    """
    Responde la pregunta usando el siguiente contexto. Si la respuesta no está en el contexto, 
    di amablemente que no tienes esa información.

    Contexto:
    {context}

    Pregunta: 
    {question}

    Instrucción: Responde con amabilidad, pensando en estudiantes universitarios. 
    No respondas cosas fuera del contexto.
    """
)

def format_docs(docs):
    return "\n\n". join(doc.page_content for doc in docs)

rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

def get_response(question: str):
    return rag_chain.invoke(question)