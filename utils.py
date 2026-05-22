import logging
import traceback
import time
from pypdf import PdfReader
import pprint
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import AzureOpenAI


import config
import log_basic_config
import cost_tracker_module


from config import AZ_ENDPOINT                  # Azure project endpoint
from config import AZ_DEPL_NAME_CHAT            # Model name for chat eg. gpt-5-chat
from config import AZ_DEPL_NAME_JUDGE           # Model name for judging model eg. gpt-5-chat
from config import AZ_DEPL_NAME_INT_AUDITOR     # Model name for model to do internal auditing eg. gpt-5-chat
from config import AZ_DEPL_NAME_CHAT_RERANKER   # Smaller model for reranking RAG chunks eg. gpt-4o-mini
from config import AZ_DEPL_NAME_EMBEDDING       # Token embedding model eg. text-embedding-3-small


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def get_reader_with_pages(file_path):
    """Get PDF reader for this file path"""
    reader = PdfReader(file_path)
    pages_data = list()

    for i_page, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            item = {
                'text': text,
                'metadata': {'source': file_path, 'page': i_page+1}
            }
            pages_data.append(item)

    return reader


def get_client(endpoint_name):
    """
    Get the client to connect to the Azure AI Foundry.

    Be sure to be logged in, eg. via Azure CLI.
    """

    token_provider = get_bearer_token_provider(
        DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
    )
    
    url = AZ_ENDPOINT
    logger.info(f'Attempting to get client from url: {url}')
    client = AzureOpenAI(
        azure_endpoint=endpoint_name,
        azure_ad_token_provider=token_provider,
        api_version="2024-02-15-preview"
    )
    logger.info(f'Got client OK, client: {client}')

    return client


def get_model_response(context, **kwargs):
    """
    Wrapped call to model with arguments.

    This is kind of a decorator, but implemented like this.

    It updates the "DB" of the call history and stores some details,
    most importantly the cost of the call.

    It also applies exponential backing off in case of some exception.
    No special exception handling done here for this demo.
    """
    response = None
    client = context['client']
    cost_tracker = context.get('cost_tracker', cost_tracker_module.CostTracker())

    i_try = 0
    while True:

        try:
            i_try += 1
            logger.info(f'Querying model {kwargs.get("model", "nav")} ... (i_try={i_try})')
            response = client.chat.completions.create(**kwargs)
            cost_tracker.get_call_cost(response, kwargs['model'])
            break

        except Exception as ex:
            logger.info(f'Got exception at i_try {i_try} of type {type(ex)}: {ex}.')
            logger.info(f'Traceback:\n{traceback.format_exc()}')
            logger.info(f'Sleeping {i_try*2} seconds before trying again.')
            time.sleep(i_try*2)

    return response


def summarise_history(client, old_messages):
    """
    Get a summary of previous messages to keep the context windows
    small. This is done to ensure that previous chat history is retained
    as good as possible. 

    For the summarisation a call is done to a model that can do that.
    """

    logger.info("Starting procedure to summarise chat history for this ensurance question/chat.")

    system_prompt = old_messages[0]
    old_history = old_messages[1:6]
    recent_history = old_messages[6:]  # Define last 6 messages as "recent history"
    
    summary_prompt = "Vat de volgende verzekeringsvraag en de gevonden feiten (zoals polisstatus en dekking) kort samen en behoudt alle tool resultaten."
    summary_messages = [
            {"role": "system", "content": summary_prompt},
            {"role": "user", "content": str(old_history)}
        ]

    logger.debug(f'Sending summary prompt:\n{pprint.pformat(summary_messages)}')
    response = client.chat.completions.create(
        model=config.AZ_DEPL_NAME_CHAT_SUMMARISER,
        messages=summary_messages
    )
    
    summary = response.choices[0].message.content
    messages = [system_prompt] + [{"role": "assistant", "content": f"SAMENVATTING VOORAFGAAND GESPREK: {summary}"}] + recent_history
    logger.info("Done summary OK")
    
    return messages


def conditions_file_path_to_product_name(file_path):
    """
    Returns the product name/type based on the policy file path.

    Shaky, yes, for this demo only.
    """
    if 'boot' in file_path.lower():
        product_name = 'boot'
    elif 'auto' in file_path.lower():
        product_name = 'auto'
    elif 'woon' in file_path.lower():
        product_name = 'woon'
    else:
        raise ValueError(f'Unable to convert file path {file_path} to product name, fix this, raising.')

    return product_name


def product_name_to_index_file_path(product_name):
    """Get FAISS index file path for product name."""
    index_file_path = f'{config.BASE_DIR_POLICY_CONDITIONS}/{product_name}-faiss-index.pkl'
    return index_file_path


def product_name_to_bm25_file_path(product_name):
    """Get BM25 file path for product name."""
    index_file_path = f'{config.BASE_DIR_POLICY_CONDITIONS}/{product_name}-bm25-scorer.pkl'
    return index_file_path


def product_name_from_file_path(file_path):
    """Get product name (type) from file path"""
    product_type = ''
    for p in ['boot', 'woon', 'auto']:
        if p in file_path:
            product_type = p

    if product_type == '':
        raise ValueError(f'Unable to find product type for {file_path}, fix this, raising.')

    logger.info(f'Matched file {file_path} to product type {product_type}')
    return product_type


def tokenize_custom(text, chars_to_remove='!?;'):
    """
    Custom tokenisation used in BM25 context.

    Creates a mapping tabel that maps specific tokesn to None
    and splits on white space. Simple.
    """
    # Creer een mapping tabel die specifieke tekens naar None (verwijdering) mapt
    table = str.maketrans('', '', chars_to_remove)
    
    tokens = text.lower().translate(table).split()
    return tokens
