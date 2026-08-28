import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

key = os.getenv("GEMINI_API_KEY")

print("Key loaded:", bool(key))
print("Key starts with:", key[:8] if key else "NONE")

client = genai.Client(api_key=key)

response = client.models.generate_content(
    model="gemini-3.6-flash",
    contents="Say exactly: Gemini connection successful"
)

print("GEMINI RESPONSE:")
print(response.text)