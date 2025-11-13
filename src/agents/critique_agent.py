"""
Critique Agent using LangChain RunnableSequence.

Pipeline:
  Query + Resolver Output → Prompt Template → Gemini LLM → Output critique.
"""
from dotenv import load_dotenv
load_dotenv()
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnableSequence
from langchain_google_genai import ChatGoogleGenerativeAI

SIGNATURE = "\n\nYours sincerely,\nGovind Yadav"

CRITIQUE_PROMPT = """
You are a Senior Site Reliability Engineer (SRE) reviewing a proposed incident resolution.

Evaluate the following:
1. Summary of the proposal
2. Strengths (correct reasoning, effective steps)
3. Issues / Gaps (incorrect assumptions, missing steps)
4. Suggested Improvements
5. Revised Resolution (if necessary)

INCIDENT QUERY:
{query}

PROPOSED RESOLUTION:
{resolution}

Respond with clear markdown headings.
"""


def critique_resolution(query: str, resolution: str, temperature: float = 0.2):
    """Critique pipeline using RunnableSequence."""
    print("[Critique Agent] Initializing Gemini LLM...")

    # Model
    llm = ChatGoogleGenerativeAI(
        model="gemini-flash-latest",
        verbose=False,
        temperature=0,
    )

    # Prompt
    prompt = PromptTemplate.from_template(CRITIQUE_PROMPT)

    # Runnable pipeline: Prompt → LLM
    critique_chain = RunnableSequence(prompt | llm)

    print("[Critique Agent] Running critique sequence...")
    result = critique_chain.invoke({"query": query, "resolution": resolution})
    critique_text = result.content if hasattr(result, "content") else str(result)

    print("[Critique Agent] Critique generated successfully.")
    return critique_text.strip() + SIGNATURE


# Example test
if __name__ == "__main__":
    fake_query = "Order API failing intermittently during peak load."
    fake_resolution = """
SUMMARY: Increased thread pool to handle load.
ROOT CAUSE: Network congestion.
FIX: Scaled API servers horizontally.
"""
    critique = critique_resolution(fake_query, fake_resolution)
    print("\n=== Critique Output ===\n")
    print(critique)
