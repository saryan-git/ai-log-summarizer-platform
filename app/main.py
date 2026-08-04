from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import httpx
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="AI Log Summarizer",
    description="Summarizes application logs using Hugging Face Inference API",
    version="1.0.0"
)

HF_API_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN")
HF_MODEL_URL = "https://api-inference.huggingface.co/models/facebook/bart-large-cnn"


class LogRequest(BaseModel):
    log: str


class SummaryResponse(BaseModel):
    summary: str
    original_length: int
    summary_length: int


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "ai-log-summarizer"}


@app.post("/summarize", response_model=SummaryResponse)
async def summarize_log(request: LogRequest):
    if not request.log.strip():
        raise HTTPException(status_code=400, detail="Log content cannot be empty")

    if not HF_API_TOKEN:
        raise HTTPException(status_code=500, detail="Hugging Face API token not configured")

    headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}
    payload = {
        "inputs": request.log,
        "parameters": {
            "max_length": 150,
            "min_length": 30,
            "do_sample": False
        }
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            response = await client.post(HF_MODEL_URL, headers=headers, json=payload)
            response.raise_for_status()
            result = response.json()

            if isinstance(result, list) and len(result) > 0:
                summary_text = result[0].get("summary_text", "")
            else:
                raise HTTPException(status_code=502, detail="Unexpected response from Hugging Face API")

            return SummaryResponse(
                summary=summary_text,
                original_length=len(request.log),
                summary_length=len(summary_text)
            )

        except httpx.HTTPStatusError as e:
            raise HTTPException(status_code=502, detail=f"Hugging Face API error: {e.response.status_code}")
        except httpx.RequestError as e:
            raise HTTPException(status_code=503, detail=f"Could not reach Hugging Face API: {str(e)}")
