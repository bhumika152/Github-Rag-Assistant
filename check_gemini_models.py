
import os
from dotenv import load_dotenv
import google.generativeai as genai

# Load .env file
load_dotenv()

# Debug check
print("GEMINI_API_KEY:", "FOUND" if os.getenv("GEMINI_API_KEY") else "NOT FOUND")
print("GITHUB_TOKEN:", "FOUND" if os.getenv("GITHUB_TOKEN") else "NOT FOUND")

# Configure Gemini
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

def check_gemini_models():
    print("\nAvailable Gemini Models:\n")
    for model in genai.list_models():
        print(model.name)

if __name__ == "__main__":
    check_gemini_models()
