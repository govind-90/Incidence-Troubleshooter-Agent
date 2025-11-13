"""
LangChain-based Resolver Agent using Gemini + HuggingFaceEmbeddings + Chroma.
"""

from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from src.services.vector_search_service import query_similar_incidents
from src.services.gemini_service import get_gemini_model

SIGNATURE = "\n\nYours sincerely,\nGovind Yadav"

RESOLVER_PROMPT_TEMPLATE = """
You are an expert DevOps troubleshooter and site reliability engineer.
You are given past incident contexts and a new incident query.
Use the context to derive insights, but never copy blindly.
Provide a clear, actionable, technical resolution plan.

CONTEXT:
{context}

NEW INCIDENT QUERY:
{query}

Your response should follow this structure:
1. SUMMARY
2. ROOT CAUSE (if inferred)
3. ACTIONABLE FIX
4. VERIFICATION STEPS
5. RISK / NOTES
"""


def resolve_incident(user_query: str, k: int = 5, temperature: float = 0.0):
    """
    Main function to resolve a new incident using Gemini + Chroma (LangChain).
    """
    print("\n [Resolver] Starting resolution pipeline...")
    print("Step 1: Retrieving similar incidents from Chroma...")
    retrieval = query_similar_incidents(user_query, k=k)
    context = retrieval["context"]
    sources = retrieval["sources"]

    if not context:
        context = "No relevant incidents found in the knowledge base."

    print("Step 2: Preparing Gemini prompt...")
    prompt = PromptTemplate(
        input_variables=["context", "query"],
        template=RESOLVER_PROMPT_TEMPLATE
    )

    print("Step 3: Initializing Gemini model via LangChain...")
    llm = get_gemini_model(temperature=temperature)

    chain = LLMChain(llm=llm, prompt=prompt, verbose=False)

    print("Step 4: Generating incident resolution via Gemini...")
    result = chain.invoke({"context": context, "query": user_query})
    llm_output = result["text"]

    final_resolution = llm_output.strip() + SIGNATURE

    print("[Resolver] Resolution generated successfully.")
    return {
        "resolution": final_resolution,
        "sources": sources,
        "raw_llm": llm_output
    }


if __name__ == "__main__":
    test_query = "Order checkout timing out when placing multiple items in cart."
    result = resolve_incident(test_query, k=3)
    print("\n=== Final Resolution ===\n")
    print(result["resolution"])
    print("\n=== Sources Used ===\n")
    for src in result["sources"]:
        print(src["metadata"] if "metadata" in src else "No metadata")
