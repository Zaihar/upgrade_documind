from fastapi import FastAPI, UploadFile, File, HTTPException
from uuid import uuid4
from pathlib import Path
from backend.llm import ingest_pdf, ask_document
from pydantic import BaseModel
import logging
from backend.logging_config import setup_logging

setup_logging()

logger = logging.getLogger(__name__)

app = FastAPI()

class ChatRequest(BaseModel):
    session_id:str
    question:str
    
sessions = {}

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

@app.post('/upload_pdf')
async def upload_pdf(pdf : UploadFile = File(...)):
    logger.info("PDF upload request received")
    if pdf.content_type != "application/pdf":
        logger.warning("Invalid PDF content type")
        raise HTTPException(status_code=400,detail="only pdf file are alowed")
    
    session_id = str(uuid4())
    
    file_path = UPLOAD_DIR/ f"{session_id}.pdf"
    
    with open(file_path,"wb") as f :
        f.write(await pdf.read())
        
    logger.info("PDF saved temporarily | session_id=%s", session_id)
        
    try:
        logger.info("Starting PDF ingestion | session_id=%s", session_id)

        ingestion_result = ingest_pdf(str(file_path))

        logger.info("PDF ingestion completed | session_id=%s", session_id)

    except Exception:
        logger.exception("PDF ingestion failed | session_id=%s", session_id)

        raise HTTPException(
            status_code=500,
            detail="PDF processing failed. Check backend logs."
        )

    finally:
        file_path.unlink(missing_ok=True)
    sessions[session_id] = ingestion_result
    logger.info("PDF ingestion completed | session_id=%s", session_id)
    
    return {
        "session_id":session_id,
        "message":"Pdf upload success"
    }
    
@app.post('/chat')
def chat(request:ChatRequest):
    logger.info("Chat request received | session_id=%s", request.session_id)
    if request.session_id not in sessions:
        raise HTTPException(status_code=400,detail="session not found") 
    ingestion_result = sessions[request.session_id]
    
    ans = ask_document(request.question,ingestion_result)
    logger.info("Answer generated successfully")
    
    return {
        "answer":ans["answer"],
        "sources":ans["sources"]
    }
    


    