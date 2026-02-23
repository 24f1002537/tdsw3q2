import os
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from google import genai
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware


load_dotenv()

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # This allows the submission site to "talk" to your local PC
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Initialize Gemini Client
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 1. Define the Schema (Same as before)
class SentimentResponse(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    rating: int = Field(ge=1, le=5)

class CommentRequest(BaseModel):
    comment: str

@app.post("/comment", response_model=SentimentResponse)
async def analyze_comment(request: CommentRequest):
    try:
        # 2. Call Gemini with Structured Output config
        response = client.models.generate_content(
            model="gemini-2.5-flash", # High-speed, free tier model
            contents=f"Analyze the sentiment of this comment: {request.comment}",
            config={
                "response_mime_type": "application/json",
                "response_schema": SentimentResponse,
            }
        )

        # 3. Parse and return
        # Gemini's 'parsed' attribute automatically handles the Pydantic conversion
        return response.parsed

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini Error: {str(e)}")