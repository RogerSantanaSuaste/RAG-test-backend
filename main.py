from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag import get_response

app = FastAPI(title="RAG API")

class UserQuery(BaseModel):
    question:str

@app.post("/ask")
async def ask_question(query: UserQuery):
    try:
        answer = get_response(query.question)
        return {"question": query.question, "answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detai=str(e))