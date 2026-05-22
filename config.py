import os

"""
Centralised place to store/fetch configuration values.
Used by various scripts that take part in this small demo ecosystem.
"""

# Name of directory with company source of knowledge, pdf files with policy conditions 
BASE_DIR_POLICY_CONDITIONS = 'policy-conditions'
BASE_DIR_BENCHMARKING = 'benchmarking'

# Azure project endpoint, this we keep in the env
AZ_ENDPOINT = os.environ.get("AZ_ENDPOINT")

# Models I used, no secrets here
# AZ_DEPL_NAME_CHAT =  'gpt-4o-global'  # 'gpt-5-chat-global' <-- too many faulty tool calling
AZ_DEPL_NAME_CHAT =  'gpt-5-chat-global'
AZ_DEPL_NAME_TEACHER = 'gpt-5-chat-global'
AZ_DEPL_NAME_JUDGE = 'gpt-5-chat-global'  
AZ_DEPL_NAME_INT_AUDITOR = 'gpt-5-chat-global'  

AZ_DEPL_NAME_CHAT_SUMMARISER = 'gpt-4o-mini-1'
AZ_DEPL_NAME_CHAT_RERANKER = 'gpt-4o-mini-1'
AZ_DEPL_NAME_EMBEDDING = "text-embedding-3-small" 

# Here we track the history of calls (and cost)
CALL_HISTORY_DB_FILE = 'call_history.json'

# Benchmarking against a set of "golden questions", store results here
EVAL_RESULTS_FILE_PATH = 'golden_questions_evaluation_result.json'

# Following flags are used to demonstrate the LLM as a judge benchmarker.
# Turning on one by one the features should increase the accuracy
# of the agent responses in agent.py, demonstrating its use.

# Send the agent response to an internal auditor before finally
# returning it, the auditor may find mistakes and fix them.
USE_INTERNAL_AUDITOR = True

# If False, only FAISS index search will be used, else FAISS+BM25 RRF
RAG_USE_RRF = True

# If True, the best ranked doc chunks (from FAISS/BM25/RRF) will be sent
# to a smaller language model to find the most relevant ones
RAG_USE_RERANKER = True

# Potentially long list of function calls for agent.
# Here we have a "DB" lookup (get_policy_status)
# and a RAG call to fetch policy conditions.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_policy_status",
            "description": "Gebruik dit voor specifieke vragen over de status of details van een bestaande polis van een klant.",
            "parameters": {
                "type": "object",
                "properties": {
                    "policy_number": {"type": "string"}
                },
                "required": ["policy_number"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_policy_conditions",
            "description": "Doorzoek de polisvoorwaarden voor een product type.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "De zoektermen om in de polisvoorwaarden te zoeken."},
                    "product_type": {
                        "type": "string",
                        "enum": ["auto", "boot", "woon"],
                        "description": "Het product type om de juiste documentatie te raadplegen"
                    }
                },
                "required": ["query", "product_type"]
            }
        }
    }
]
