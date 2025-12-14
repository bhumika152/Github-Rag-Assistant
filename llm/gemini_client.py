"""
Google Gemini API client for generating answers
"""
import google.generativeai as genai
from config.settings import Settings
from utils.logger import logger

class GeminiClient:
    """Client for interacting with Google Gemini API"""
    
    def __init__(self):
        genai.configure(api_key=Settings.GEMINI_API_KEY)
        self.model = genai.GenerativeModel(Settings.GEMINI_MODEL)
        logger.info(f"Initialized Gemini model: {Settings.GEMINI_MODEL}")
    
    def generate_answer(self, query: str, context: str) -> str:
        """Generate answer using retrieved context"""
        
        prompt = f"""You are an expert code assistant analyzing a GitHub repository. 
Based on the provided code context, answer the user's question accurately and concisely.

**Instructions:**
- Use ONLY the information from the provided context
- If the context doesn't contain relevant information, say so clearly
- Reference specific files when mentioning code
- Provide code snippets when relevant
- Be precise and technical
- If multiple files are relevant, mention all of them

**Code Context:**
{context}

**User Question:**
{query}

**Answer:**"""
        
        try:
            logger.info("Generating answer with Gemini...")
            response = self.model.generate_content(prompt)
            answer = response.text
            logger.info("Answer generated successfully")
            return answer
        
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            raise Exception(f"Failed to generate answer: {str(e)}")
    
    def generate_summary(self, documents_info: str) -> str:
        """Generate repository summary"""
        
        prompt = f"""Analyze this GitHub repository structure and provide a concise summary.

**Repository Information:**
{documents_info}

**Provide:**
1. Main purpose and type of project
2. Key technologies and languages used
3. Primary components and structure
4. Notable features or patterns

Keep the summary concise (3-5 sentences)."""
        
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            logger.error(f"Error generating summary: {e}")
            return "Unable to generate repository summary."