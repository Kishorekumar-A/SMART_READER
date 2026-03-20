from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from google import genai
import os
import base64
import PyPDF2
import io

# -------------------------
# Setup
# -------------------------

app = FastAPI()

# Allow Expo app to communicate with this backend easily
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Download NLTK data (run once)
@app.on_event("startup")
def download_nltk():
    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('stopwords')
# Make sure to set YOUR_API_KEY in the environment or replace this
api_key = os.getenv("GOOGLE_API_KEY")
client = genai.Client(api_key=api_key)

if not api_key:
    raise ValueError("GOOGLE_API_KEY not set")
# -------------------------
# Request Model
# -------------------------

class PDFInput(BaseModel):
    pdf_base64: str

# -------------------------
# Step 1: Extract Text & Difficult Words
# -------------------------

def extract_text_from_pdf(base64_string: str) -> str:
    pdf_bytes = base64.b64decode(base64_string)
    reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
    text = ""
    # Extract from first 3 pages to save tokens and processing time
    num_pages = min(3, len(reader.pages))
    for i in range(num_pages):
        page_text = reader.pages[i].extract_text()
        if page_text:
            text += page_text + " "
    return text

def get_difficult_words(text: str):
    words = word_tokenize(text)
    stop_words = set(stopwords.words('english'))

    filtered_words = [
        word.lower() for word in words
        if word.isalpha() and word.lower() not in stop_words
    ]

    unique_words = list(set(filtered_words))

    # Filter longer words (basic difficulty)
    difficult_words = [word for word in unique_words if len(word) > 6]

    return difficult_words # limit to avoid quota issues

# -------------------------
# Step 2: Get Meanings from Gemini
# -------------------------

def get_meanings(words: List[str]):
    if not words:
        return "No difficult words found in the first few pages of the document."
        
    prompt = f"""
You are a dictionary assistant.

For each word , give:
1. Simple meaning

Rules:
- Keep explanations short and clear
- Do not use complex vocabulary in meanings
- Output should be clean and easy to read

Words:
{words}
"""

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",  # Switched to flash for more generous free-tier quotas!
            contents=prompt
        )
        clean_text = response.text.replace("**", "")
        return clean_text
    except Exception as e:
        return f"Error: {str(e)}"
    
# -------------------------
# API Endpoint
# -------------------------

@app.post("/analyze-pdf")
def analyze_pdf(input: PDFInput):
    # Instead of requesting raw text, we accept the PDF from Expo and parse it here!
    text = extract_text_from_pdf(input.pdf_base64)
    
    if not text.strip():
        return {
            "difficult_words": [],
            "meanings": "Could not extract text from the PDF. It might be empty or scanned as an image without OCR."
        }
        
    difficult_words = get_difficult_words(text)
    meanings = get_meanings(difficult_words)

    return {
        "difficult_words": difficult_words,
        "meanings": meanings
    }