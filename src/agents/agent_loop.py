"""
Configurable Self-Refinement Agent Loop (uses feedback-aware retrieval)

Pipeline:
    User Query
        ↓
    [Resolver → Critique → Refinement] × N iterations
        ↓
    Final Output returned to user

Uses:
    - gemini-flash-latest (temperature=0)
    - data/chroma_db
    - dotenv for GEMINI_API_KEY
"""

import os
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnableSequence
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from typing import Any, Dict, cast

# Import your feedback-aware search function
from src.services.vector_search_service import query_similar_incidents

# ---------------------------------------------------------------------------
#  Load Environment
# ---------------------------------------------------------------------------
load_dotenv()

CHROMA_DB_PATH = "data/chroma_db"
MODEL_NAME = "gemini-flash-latest"
TEMPERATURE = 0

SIGNATURE = "\n\nYours sincerely,\nGovind Yadav"

# ---------------------------------------------------------------------------
#  Prompt Templates
# ---------------------------------------------------------------------------

RESOLVER_PROMPT = """
You are an experienced DevOps troubleshooter.
Use the provided incident logs and context to propose a realistic, actionable resolution plan.

CONTEXT:
{context}

INCIDENT QUERY:
{query}

Respond with:
1. SUMMARY
2. ROOT CAUSE
3. ACTIONABLE FIX
4. VERIFICATION STEPS
5. RISK / NOTES
"""

CRITIQUE_PROMPT = """
You are a Senior SRE reviewing a junior engineer's proposed incident resolution.

Evaluate the following:
1. Briefly summarize the proposal.
2. Highlight its strengths.
3. Point out flaws, missing aspects, or risky steps.
4. Suggest specific improvements.
5. Provide a refined, improved version of the resolution.

INCIDENT QUERY:
{query}

PROPOSED RESOLUTION:
{resolution}

Respond with markdown headings:
## Summary
## Strengths
## Issues / Gaps
## Suggested Improvements
## Revised Resolution
"""

# ---------------------------------------------------------------------------
#  Agent Loop Function
# ---------------------------------------------------------------------------

def run_agent_loop(user_query: str, k: int = 5, iterations: int = 2) -> str:
    """
    Configurable Resolver–Critique refinement loop using explicit feedback-aware retrieval.
    """
    print(f"\n[Agent Loop] Starting pipeline with {iterations} iterations...")
    print(f"Model: {MODEL_NAME}, Temperature: {TEMPERATURE}")
    print(f"Chroma DB Path: {CHROMA_DB_PATH}")

    # -----------------------------
    # Optional: initialize vectordb (if you need it elsewhere)
    # -----------------------------
    # embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    # vectordb = Chroma(persist_directory=CHROMA_DB_PATH, embedding_function=embeddings)
    # (we're using query_similar_incidents() which internally handles embeddings/chroma)

    # -----------------------------
    # Initialize Gemini Models
    # -----------------------------
    resolver_llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME, verbose=False, temperature=TEMPERATURE
    )
    critique_llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME, verbose=False, temperature=TEMPERATURE
    )

    # -----------------------------
    # Define Prompt Templates
    # -----------------------------
    resolver_prompt = PromptTemplate.from_template(RESOLVER_PROMPT)
    critique_prompt = PromptTemplate.from_template(CRITIQUE_PROMPT)

    # Build simple runnable chains for prompt -> llm
    resolver_chain = resolver_prompt | resolver_llm
    critique_chain = critique_prompt | critique_llm

    # -----------------------------
    # Iterative Refinement Loop
    # -----------------------------
    critique_text = ""
    resolution = ""
    all_iterations_output = []

    for i in range(1, iterations + 1):
        print(f"\n🔁 [Iteration {i}/{iterations}] Preparing resolver input...")

        # If there is previous critique feedback, include it in the query text we will search on.
        effective_query_for_search = user_query
        if critique_text:
            effective_query_for_search = f"{user_query}\n\nPrevious Critique Feedback:\n{critique_text}"

        # -----------------------------
        # USE FEEDBACK-AWARE RETRIEVAL (important)
        # -----------------------------
        print(f"🔍 Running feedback-aware similarity search for: '{effective_query_for_search[:120]}' (k={k})")
        retrieval = query_similar_incidents(effective_query_for_search, k=k)
        context = retrieval.get("context", "")
        sources = retrieval.get("sources", [])
        print(f"✅ Retrieved context length: {len(context)} characters; sources: {len(sources)}")

        # -----------------------------
        # Build resolver input and run resolver_chain
        # -----------------------------
        resolver_input = {"context": context, "query": effective_query_for_search}
        resolver_result = resolver_chain.invoke(resolver_input)
        resolution = str(getattr(resolver_result, "content", resolver_result))
        print("Resolver generated a resolution.")

        # -----------------------------
        # Run Critique using the original user_query (not the expanded search text)
        # -----------------------------
        print("Running Critique Agent...")
        critique_result = critique_chain.invoke({"query": user_query, "resolution": resolution})
        critique_text = str(getattr(critique_result, "content", critique_result))
        print("Critique completed.")

        all_iterations_output.append(
            f"### Iteration {i}\n\n#### Proposed Resolution\n{resolution.strip()}\n\n"
            f"#### Critique Report\n{critique_text.strip()}\n"
        )

    # -----------------------------
    # Combine Outputs
    # -----------------------------
    final_output = "\n\n---\n\n".join(all_iterations_output) + SIGNATURE
    print("\n[Agent Loop] Completed all iterations successfully.")

    return final_output


# ---------------------------------------------------------------------------
#  Test Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    query = "Checkout service returns 504 Gateway Timeout during flash sales."
    result = run_agent_loop(query, k=3, iterations=2)
    print("\n=== FINAL OUTPUT ===\n")
    print(result)
