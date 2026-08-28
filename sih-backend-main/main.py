import os
import asyncio
from dotenv import load_dotenv

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from google import genai
from google.genai import types


# =========================================================
# ENV
# =========================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is missing from .env"
    )


# =========================================================
# GEMINI
# =========================================================

client = genai.Client(
    api_key=GEMINI_API_KEY
)


# =========================================================
# FASTAPI
# =========================================================

app = FastAPI(
    title="MediKiosk AI Backend"
)


# =========================================================
# CORS
# =========================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# ROOT
# =========================================================

@app.get("/")
async def root():

    return {
        "status": "success",
        "message": "MediKiosk AI Backend is running"
    }


# =========================================================
# HEALTH
# =========================================================

@app.get("/health")
async def health():

    return {
        "status": "success",
        "gemini": "connected"
    }


# =========================================================
# GENERATE SUMMARY
# =========================================================

@app.post("/generate-summary")
async def generate_summary(
    patient_answers: str = Form(...),
    prescription_image: UploadFile = File(...)
):

    print("\n====================================")
    print("REQUEST RECEIVED")
    print("====================================")

    print("Patient answers received:")
    print(patient_answers)

    print("\nFile:")
    print(prescription_image.filename)

    print("Content type:")
    print(prescription_image.content_type)


    # =====================================================
    # READ IMAGE
    # =====================================================

    try:

        image_bytes = await prescription_image.read()

        print("\nImage bytes:", len(image_bytes))

        if not image_bytes:

            raise HTTPException(
                status_code=400,
                detail="Uploaded prescription is empty."
            )

    except Exception as e:

        print("IMAGE READ ERROR:", e)

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )


    # =====================================================
    # CHECK IMAGE TYPE
    # =====================================================

    mime_type = prescription_image.content_type

    allowed_types = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]

    if mime_type not in allowed_types:

        raise HTTPException(
            status_code=400,
            detail=(
                "Please upload a JPG, PNG or WEBP prescription image."
            )
        )


    # =====================================================
    # PROMPT
    # =====================================================

    prompt = f"""
You are a medical documentation assistant helping a doctor.

Review the patient's consultation information and the uploaded
prescription image.

PATIENT INFORMATION:

{patient_answers}

Create a professional doctor-facing consultation summary.

Include:

- Patient information
- Main complaint
- Symptoms
- Relevant medical history
- Prescription medicines visible in the image
- Dosage/frequency if clearly readable
- Important observations
- Points the doctor should review

Do not invent information.

If something cannot be read from the prescription, say so.

Do not provide a definitive diagnosis.

Format the response clearly with headings and bullet points.
"""


    # =====================================================
    # GEMINI CONTENT
    # =====================================================

    contents = [
        types.Part.from_bytes(
            data=image_bytes,
            mime_type=mime_type
        ),
        prompt
    ]


    # =====================================================
    # GEMINI CALL
    # =====================================================

    try:

        print("\nSending image + patient information to Gemini...")
        print("Waiting for Gemini response...")

        response = await asyncio.wait_for(

            asyncio.to_thread(
                client.models.generate_content,

                model="gemini-3.6-flash",

                contents=contents
            ),

            timeout=60
        )

        print("\nGemini response received!")


    except asyncio.TimeoutError:

        print("\nGEMINI TIMEOUT")

        raise HTTPException(
            status_code=504,
            detail="Gemini took too long to respond."
        )


    except Exception as e:

        print("\nGEMINI ERROR:")
        print(repr(e))

        raise HTTPException(
            status_code=500,
            detail=f"Gemini error: {str(e)}"
        )


    # =====================================================
    # GET TEXT
    # =====================================================

    try:

        summary = response.text

    except Exception:

        summary = None


    if not summary:

        print("\nGemini returned no text.")

        raise HTTPException(
            status_code=500,
            detail="Gemini returned an empty response."
        )


    # =====================================================
    # SUCCESS
    # =====================================================

    print("\n====================================")
    print("SUMMARY GENERATED SUCCESSFULLY")
    print("====================================")

    print(summary)


    return {
        "status": "success",
        "summary": summary
    }