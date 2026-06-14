"""
AI Crop Advisory Bot — FastAPI Backend
Uses Google Gemini API + RAG-style context injection
Author: Bhaswati Parashar
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import google.generativeai as genai
import os
from knowledge_base import get_relevant_context

app = FastAPI(title="AI Crop Advisory Bot", version="1.0.0")

# CORS — allow frontend to talk to backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure Gemini
genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-1.5-flash")

# ── Request / Response Schemas ──────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    soil_type: str = ""
    season: str = ""
    location: str = ""

class ChatResponse(BaseModel):
    reply: str
    context_used: list[str]

class CropRecommendRequest(BaseModel):
    nitrogen: float
    phosphorus: float
    potassium: float
    temperature: float
    humidity: float
    ph: float
    rainfall: float

# ── RAG-powered Chat Endpoint ────────────────────────────────────────────────

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    Main chatbot endpoint. Uses RAG: retrieves relevant crop knowledge
    then augments the Gemini prompt with that context.
    """
    # Step 1: Retrieve relevant context from knowledge base (RAG)
    context_chunks = get_relevant_context(req.message)
    context_text = "\n".join(context_chunks)

    # Step 2: Build augmented prompt
    user_context = ""
    if req.soil_type:
        user_context += f"Soil Type: {req.soil_type}\n"
    if req.season:
        user_context += f"Season: {req.season}\n"
    if req.location:
        user_context += f"Location/Region: {req.location}\n"

    prompt = f"""You are AgriSeva, an expert AI crop advisory assistant for Indian farmers.
You give practical, precise advice about crop selection, disease detection, soil management,
irrigation, and pest control. Always be concise, friendly, and use simple language.

KNOWLEDGE BASE CONTEXT (use this to answer):
{context_text}

FARMER'S DETAILS:
{user_context if user_context else "Not provided"}

FARMER'S QUESTION:
{req.message}

Provide a helpful, actionable response. If recommending crops, mention 2-3 options with reasons.
If discussing disease, mention symptoms, cause, and treatment. End with one practical tip.
"""

    try:
        response = model.generate_content(prompt)
        return ChatResponse(
            reply=response.text,
            context_used=context_chunks[:2]  # Return top 2 context chunks used
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini API error: {str(e)}")


# ── Crop Recommendation Endpoint (ML-style logic) ───────────────────────────

@app.post("/recommend-crop")
async def recommend_crop(req: CropRecommendRequest):
    """
    Takes soil/weather parameters and uses Gemini to recommend best crops.
    Simulates what your Random Forest model does, but via LLM reasoning.
    """
    prompt = f"""You are an expert agricultural scientist. Based on the following soil and 
weather parameters, recommend the TOP 3 most suitable crops for an Indian farmer.
For each crop give: name, reason (1 sentence), and expected yield potential.

Parameters:
- Nitrogen (N): {req.nitrogen} kg/ha
- Phosphorus (P): {req.phosphorus} kg/ha  
- Potassium (K): {req.potassium} kg/ha
- Temperature: {req.temperature}°C
- Humidity: {req.humidity}%
- Soil pH: {req.ph}
- Rainfall: {req.rainfall} mm

Respond in this exact JSON format:
{{
  "recommendations": [
    {{"crop": "name", "reason": "one sentence", "yield_potential": "High/Medium/Low", "growing_period": "X months"}},
    {{"crop": "name", "reason": "one sentence", "yield_potential": "High/Medium/Low", "growing_period": "X months"}},
    {{"crop": "name", "reason": "one sentence", "yield_potential": "High/Medium/Low", "growing_period": "X months"}}
  ],
  "soil_health": "brief assessment",
  "key_advisory": "one important tip"
}}
"""
    try:
        response = model.generate_content(prompt)
        import json, re
        # Extract JSON from response
        text = response.text
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
        return {"raw_response": text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Disease Detection Advisory ───────────────────────────────────────────────

@app.post("/disease-advisory")
async def disease_advisory(crop: str, symptoms: str):
    """
    Given a crop name and described symptoms, returns disease diagnosis and treatment.
    """
    prompt = f"""You are a plant pathologist AI. A farmer describes these symptoms on their {crop} crop:

"{symptoms}"

Provide:
1. Most likely disease name
2. Causal organism (fungus/bacteria/virus/pest)
3. Severity (Low/Medium/High)
4. Immediate treatment (organic option + chemical option)
5. Prevention for next season

Be specific and practical. Format clearly with numbered points."""

    try:
        response = model.generate_content(prompt)
        return {"crop": crop, "symptoms": symptoms, "advisory": response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    return {"status": "AgriSeva Bot is running 🌾", "model": "gemini-1.5-flash"}
