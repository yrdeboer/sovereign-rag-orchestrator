import logging
import sys
import pickle
import numpy as np

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import AzureOpenAI
import faiss

import config
import utils
import log_basic_config

from config import AZ_DEPL_NAME_EMBEDDING 


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def get_chunks_for_reader(reader, product_type, file_path):
    """
    Get text chunks from the PDF reader into text chunks for indexing.

    The strategy is to split the text into overlapping chunks.
    Importantly: we also store (some) meta-data for later use in RAG setup.

    Returns a list of such chunks with metadata.
    """

    # Chunks are going to be 1000 characters with an overlap of 150
    # and we specify the separation characters.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1250,
        chunk_overlap=250,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_text = ""
    page_map = [] # List of tuples: (start_index, page_number)

    current_idx = 0
    for i, page in enumerate(reader.pages):
        page_text = page.extract_text() or ""
        page_nr = i + 1
        page_map.append((current_idx, page_nr))

        if i > 0:
            all_text += f"<einde pagina nr: {page_nr - 1}>"
        all_text += f"<begin pagina nr: {page_nr}>"
        all_text += page_text + "\n"
        current_idx = len(all_text)
    
    chunks = splitter.split_text(all_text)

    final_chunks = []
    for chunk in chunks:

        # Find starting position of this chunk in the all_text string
        start_pos = all_text.find(chunk) 
        
        # Find page number as metadata example
        page_number = 1
        for start_idx, p_num in page_map:
            if start_pos >= start_idx:
                page_number = p_num
            else:
                break

        final_chunks.append({
            "content": chunk,
            "metadata": {"source": file_path, "page": page_number, 'product_type': product_type}
        })

    logger.info(f'    Returning {len(final_chunks)} chunks for {product_type}')
    return final_chunks


def get_embeddings(client, chunks, deployment_name_embedding):
    """
    Get the embeddings for the chunks.

    The work is done by an embedding model that we have deployed.
    """
    texts_to_embed = [chunk["content"] for chunk in chunks]

    logger.info(f"Vectorising {len(texts_to_embed)} chunks ...")

    response = client.embeddings.create(
        input=texts_to_embed,
        model=deployment_name_embedding)

    # Convert to Matrix V x R^{N x 1536} as 4-byte floats
    embeddings = np.array([data.embedding for data in response.data]).astype('float32')

    logger.info('Done vectorising OK')
    
    return embeddings


def embeddings_index_to_pickle(embeddings, chunks, input_file_path):
    """
    Create the embeddings index and store to file as pickle.

    Of course the file is a placeholder for a proper DB.
    """

    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    product_name = utils.conditions_file_path_to_product_name(input_file_path)
    output_file_path = utils.product_name_to_index_file_path(product_name)
    
    index.add(embeddings.astype('float32'))
    
    logger.info(f"Built FAISS Index with {index.ntotal} chunks.")
    
    with open(output_file_path, "wb") as f:
        pickle.dump({"index": index, "chunks": chunks}, f)
        logger.info(f'Picke dump OK, outputfile: {output_file_path}')

    return index
        

def main(voorwaarden_file_paths):
    """
    It determines the product type from the input file name, boot, auto or woon.
    Then it reads the words from the pdf.
    It converts them to chunk, with overlap and meta-data like page nr.
    Then it creates a FAISS index file from it using an Azure deployed tokenizer.
    The result is stored locally.
    """

    client = utils.get_client(config.AZ_ENDPOINT)
    for file_path in voorwaarden_file_paths:
        logger.info(f'Starting processing of {file_path}')
        product_type = utils.product_name_from_file_path(file_path)
        reader = utils.get_reader_with_pages(file_path)
        chunks = get_chunks_for_reader(reader, product_type, file_path)
        embeddings = get_embeddings(client, chunks, AZ_DEPL_NAME_EMBEDDING)
        embeddings_index_to_pickle(embeddings, chunks, file_path)

    return 0

    
if __name__ == '__main__':

    """
    This script takes pdf files and converts them to a FAISS index
    for vector searches and stores those to file.

    This used by our RAG agent (agent.py).
    """
    
    if len(sys.argv) < 2:
        logger.info(f'Usage: {sys.argv[0]} [*pdf, files with policy conditions to store as vector index for RAG]')
        ret_val = 1

    else:
        file_paths = sys.argv[1:]
        logger.info(f'Got {len(file_paths)} policy voorwaarden OK.')
        ret_val = main(file_paths)

    logger.info(f'Done, exiting with {ret_val}.')
    exit(ret_val)
