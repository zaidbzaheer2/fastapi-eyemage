from fastapi import APIRouter, HTTPException, Path
from fastapi import Depends
from fastapi import Request
from app.services.vlm_service import VLMService, get_vlm_service
from app.services.llm_service import LLMService, get_llm_service
from pydantic import BaseModel
from fastapi import File, UploadFile, Form, Depends, HTTPException

api_router = APIRouter(tags=["api"])

@api_router.post("/generate-response-llm")
async def generate_response_llm(
    prompt: str = Form(...),
    image: UploadFile = File(...),
    llm_service: LLMService = Depends(get_llm_service),
):
    try:
        response = await llm_service.generate_response(prompt, image)
        return {"response": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@api_router.post("/generate-response")
async def generate_response(
    prompt: str = Form(...),
    image: UploadFile = File(...),
    vlm_service: VLMService = Depends(get_vlm_service),
):
    try:
        response = await vlm_service.generate_response(
            prompt=prompt,
            image=image,
        )
        return {"response": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
