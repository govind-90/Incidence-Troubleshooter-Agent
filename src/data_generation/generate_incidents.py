"""
Generate synthetic troubleshooting documents for an e-commerce system using LangChain.

Services:
- Customer-Service
- Product-Service
- Order-Service
- Cross-Service (multi-service incidents)

Each incident contains:
    - incident_id
    - service
    - incident_description
    - root_cause_analysis
    - fixes_applied

Output:
    data/synthetic_incidents/<service>_incidents.json
"""

import os
import json
import time
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

# Load environment variables
load_dotenv()

# Define output schema
class Incident(BaseModel):
    incident_id: str = Field(description="Unique incident identifier")
    service: str = Field(description="Service name")
    incident_description: str = Field(description="Technical issue summary")
    root_cause_analysis: str = Field(description="Clear technical reasoning")
    fixes_applied: str = Field(description="Solution implemented")


class CrossServiceIncident(BaseModel):
    incident_id: str = Field(description="Unique incident identifier")
    affected_services: list[str] = Field(description="List of affected services")
    incident_description: str = Field(description="Technical issue summary")
    root_cause_analysis: str = Field(description="Clear technical reasoning")
    fixes_applied: str = Field(description="Solution implemented")


# Initialize LangChain components
llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.7)
parser = JsonOutputParser(pydantic_object=Incident)
cross_service_parser = JsonOutputParser(pydantic_object=CrossServiceIncident)

# Configuration
SERVICES = ["Customer-Service", "Product-Service", "Order-Service"]
INCIDENTS_PER_SERVICE = 50
CROSS_SERVICE_COUNT = 10
OUTPUT_DIR = "data/synthetic_incidents"


def generate_incident(service: str, incident_id: str) -> dict:
    """Generate a single synthetic troubleshooting incident using LangChain."""
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a DevOps engineer documenting incidents for an e-commerce platform."),
        ("user", """Generate a unique and realistic incident for the {service} service.

Incident ID: {incident_id}

Create a JSON object with:
- incident_id: {incident_id}
- service: {service}
- incident_description: Detailed technical issue summary (be specific and realistic)
- root_cause_analysis: Clear technical reasoning explaining why it happened
- fixes_applied: Concrete solution that was implemented

Make it unique, realistic, and specific to {service}.

{format_instructions}""")
    ])
    
    chain = prompt | llm | parser
    
    try:
        incident = chain.invoke({
            "service": service,
            "incident_id": incident_id,
            "format_instructions": parser.get_format_instructions()
        })
        print(f"Generated incident {incident_id} for {service}")
        return incident
    except Exception as e:
        print(f"Error generating {incident_id} for {service}: {e}")
        return {
            "incident_id": incident_id,
            "service": service,
            "incident_description": "Error generating data",
            "root_cause_analysis": str(e),
            "fixes_applied": "N/A"
        }


def generate_service_incidents():
    """Generate incidents for each microservice."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for service in SERVICES:
        incidents = []
        print(f"Generating {INCIDENTS_PER_SERVICE} incidents for {service}")
        
        for i in range(1, INCIDENTS_PER_SERVICE + 1):
            incident_id = f"{service[:3].upper()}-{i:03d}"
            incident = generate_incident(service, incident_id)
            incidents.append(incident)
            time.sleep(1)

        # Save incidents for this service
        path = os.path.join(OUTPUT_DIR, f"{service.lower().replace('-', '_')}_incidents.json")
        with open(path, "w") as f:
            json.dump(incidents, f, indent=4)
        print(f"Saved {len(incidents)} incidents for {service} to {path}")


def generate_cross_service_incidents():
    """Generate incidents that span multiple services."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    incidents = []

    print(f"Generating {CROSS_SERVICE_COUNT} cross-service incidents")

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a DevOps engineer documenting complex cross-service incidents."),
        ("user", """Generate a unique cross-service incident affecting multiple services in an e-commerce platform.

Incident ID: {incident_id}
Services involved: {services}

Create a JSON object with:
- incident_id: {incident_id}
- affected_services: List of service names (e.g., ["Customer-Service", "Order-Service"])
- incident_description: Explain which services failed and how they interacted
- root_cause_analysis: Technical explanation (e.g., dependency failure, API integration issue)
- fixes_applied: Technical resolution applied across multiple services

Make it realistic with proper service dependencies and integration issues.

{format_instructions}""")
    ])
    
    chain = prompt | llm | cross_service_parser

    for i in range(1, CROSS_SERVICE_COUNT + 1):
        incident_id = f"CRS-{i:03d}"
        
        try:
            incident = chain.invoke({
                "incident_id": incident_id,
                "services": ", ".join(SERVICES),
                "format_instructions": cross_service_parser.get_format_instructions()
            })
            incidents.append(incident)
            print(f"Generated cross-service incident {incident_id}")
            time.sleep(1)
        except Exception as e:
            print(f"Error generating cross-service {incident_id}: {e}")
            continue

    path = os.path.join(OUTPUT_DIR, "cross_service_incidents.json")
    with open(path, "w") as f:
        json.dump(incidents, f, indent=4)
    print(f"Saved cross-service incidents to {path}")


def main():
    print("Starting synthetic incident generation with LangChain...")
    generate_service_incidents()
    generate_cross_service_incidents()
    print("All synthetic incidents generated successfully.")


if __name__ == "__main__":
    main()