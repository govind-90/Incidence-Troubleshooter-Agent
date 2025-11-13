"""
LangChain-based Gemini service wrapper.
Provides a simple interface to initialize a Gemini LLM and run prompts.
"""
from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI

def get_gemini_model(model_name: str = "gemini-flash-latest", temperature: float = 0.0):
    """
    Initialize and return a LangChain ChatGoogleGenerativeAI LLM instance.
    """
    print("🔹 Initializing Gemini LLM via LangChain wrapper...")
    llm = ChatGoogleGenerativeAI(
        model="gemini-flash-latest",
        temperature=0,
        verbose=False
    )
    return llm
