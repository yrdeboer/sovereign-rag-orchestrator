import logging
import pickle
import pprint
import json
import pickle
import random
import numpy as np

import log_basic_config
import config
import utils


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)



def get_faiss_index_and_chunks(product_type):

    ret_val = (None, None)
    with open(utils.product_name_to_index_file_path(product_type), "rb") as f:
        d = pickle.load(f)
        ret_val = d['index'], d['chunks']
        logger.info(f'Got index and chunks OK for {product_type}')

    return ret_val


def rank_chunks_via_faiss(context, query, product_type):
    
    client = context['client']
    query_vector = client.embeddings.create(
        input=[query],
        model=config.AZ_DEPL_NAME_EMBEDDING
    ).data[0].embedding
    logger.info('Got query embedding vector OK')
    
    index, chunks = get_faiss_index_and_chunks(product_type)
    _, I = index.search(np.array([query_vector]).astype('float32'), k=len(chunks))
    logger.info('Index search done.')

    return I[0], chunks


def rank_chunks_via_bm25(query, product_type):

    input_file = utils.product_name_to_bm25_file_path(product_type)
    with open(input_file, 'rb') as fin:
        bm25_scorer = pickle.load(fin)

    query_tokenized = utils.tokenize_custom(query)        
    scores = bm25_scorer.get_scores(query_tokenized)
    indices_sorted = np.argsort(scores)[::-1]

    return indices_sorted


def rank_with_reranker(context, query, product_type, chunk_ids, chunks, chunk_count_from_reranker):

    """
    This function asks a smaller lanuage model to rerank most relevant
    chunks as final result for a RAG call.

    Args:
      context:      Dictionary with context variables, like AzureOpenAI client and session manager.
      query:        User prompt to determine which chunk is most relevant
      product_type: auto, boot or woon, type of ensurance product
      chunk_ids:    IDs of chunks for reranker to consider
      chunks:       All chunks in a list, including those referenced by chunk_ids
      chunk_count_from_reranker: Required number of chunk IDs that reranker should return

    Returns:
      It returns the chunk IDs choosen bij the reranker, list of ints, length chunk_count_from_reranker.
    """

    random_ints = [random.randint(1, len(chunks)) for _ in range(chunk_count_from_reranker)]
    example_str = ','.join([str(i) for i in random_ints])

    system_prompt = f"""
    Geef aan welke {chunk_count_from_reranker} van onderstaande tekstfragementen tezamen als 1 geheel
    (dus niet elk apart maar complementair), de meeste informatie bevatten om de vraag: "{query}" te kunnen beantwoorden
    rekening houdende met het product type {product_type}.
    Maak ook een keus als er niet echt een best passende is.
    Merk op dat de chunks aangegeven zijn met "chunk_id" en dan een integer, beginnende bij 0.

    Belangrijk: Retourneer je antwoord altijd in JSON format zoals in dit voorbeeld:

    {{
      'chunk_ids': [{example_str}],  # Lijst met chunk_ids, attentie: lengte moet {chunk_count_from_reranker} zijn.
      'motivation': 'Hier zeer kort de motivatie'
    }}
    Controleer of gekozen chunk ids daadwerkelijk in de tekst genoemd, zo niet, begin dan opnieuw.
    """

    for chunk_id in chunk_ids:
        chunk = chunks[chunk_id]
        system_prompt += f'\nchunk-id={chunk_id}:\n{chunk["content"]}\n'

    messages = [{'role': 'system', 'content': system_prompt}]

    logger.debug(f'Sending to ranker:\n{pprint.pformat(messages)}')
    
    response = utils.get_model_response(
        context,
        model=config.AZ_DEPL_NAME_CHAT_RERANKER,
        messages=messages,
        temperature=0,
        response_format={ "type": "json_object" }
    )

    response_message = response.choices[0].message.content
    logger.debug(f'Got response:\n{response_message}')

    msg_json = json.loads(response_message)
    try:
        best_chunk_ids = msg_json['chunk_ids']

        for chunk_id in best_chunk_ids:
            logger.debug('--' * 30)
            logger.debug(f'{chunk_id}:\n{pprint.pformat(chunks[chunk_id])}')
        
    except Exception as ex:
        logger.error(f'Got exception receiving chunk id: {ex}. Setting best_chunk_ids to empty list. Check this!')
        best_chunk_ids = list()

    return best_chunk_ids

def rank_rrf(ranked_faiss, ranked_bm25):

    """
    This function combines two ranked lists of chunks and applies Reciprocal Rank Fusion (RRF)
    to obtain a new ranking in which both rankings add equally.

    This is a very powerful method of determining relevance.

    Args:
        ranking_1: List of chunk IDs, sorted from most to least relevant.
        ranking_2: Second list of chunk IDs, sorted from most to least relevant.
        k: Soothing constant (default 60).
        
    Returns:
        A list of chunk IDs in the new fused order of ranking, most relevant first.
    """
    k =  60.
    rrf_scores = {}

    for rank, chunk in enumerate(ranked_faiss, start=1):
        if chunk not in rrf_scores:
            rrf_scores[chunk] = 0
        rrf_scores[chunk] += 1 / (k + rank)

    for rank, chunk in enumerate(ranked_bm25, start=1):
        if chunk not in rrf_scores:
            rrf_scores[chunk] = 0
        rrf_scores[chunk] += 1 / (k + rank)

    sorted_chunks = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
    sorted_chunks = [int(i) for i in sorted_chunks]

    return sorted_chunks


def format_result_string(context, query, product_type, best_chunks):

    result = ''
    for chunk in best_chunks:
        bron = chunk['metadata']['source']
        pagina = chunk['metadata']['page']
        content = chunk['content']
        result += '\n'
        result += f'<begin chunk pagina nr {pagina}>\n'
        result+= f"Bron: {bron}.\n{content}\n"
        result += '<einde chunk>\n'
    return result


def search_policy_conditions(context, query, product_type):

    """
    Search FAISS index and return N results ranked by dense score.
    Search also via BM25 and rank accordingly.
    Select best M results using Reciprocal Rank Fusion.

    Then send best M to get best O from smaller model.

    Note that there is (lots of) room for optimisation. Though, all
    elements are here to demonstrate the knowledge and know-how to
    make it work. This RRF RAG implementation is quite powerfull.
    """

    chunk_count_for_reranker = 10
    chunk_count_from_reranker = 3
    
    logger.info(f"Calling RAG Tool for {product_type} with query:\n{query}")
    
    chunk_ids_faiss, chunks = rank_chunks_via_faiss(context, query, product_type)
    logger.info(f'Top 10 indices: {chunk_ids_faiss[0:10]} (FAISS)')
    if config.RAG_USE_RRF:
        chunk_ids_bm25 = rank_chunks_via_bm25(query, product_type)
        logger.info(f'Top 10 indices: {chunk_ids_bm25[0:10]} (BM25)')
        chunk_ids_rrf = rank_rrf(chunk_ids_faiss, chunk_ids_bm25)
        logger.info(f'Top 10 indices: {chunk_ids_rrf[0:10]} (RRF)')
    else:
        logger.warning('Flag to use RRF False, skipping BM25 and RRF, sticking to FAISS.')
        chunk_ids_rrf = chunk_ids_faiss

    if config.RAG_USE_RERANKER:
        chunk_ids_for_reranker = chunk_ids_rrf[0:chunk_count_for_reranker]
        chunk_ids_reranker = rank_with_reranker(context, query, product_type, chunk_ids_for_reranker, chunks, chunk_count_from_reranker)
        logger.info(f'Final best chunk IDs from re-ranker: {chunk_ids_reranker}')
    else:
        logger.warning(f'Flag to use reranker False, taking best {chunk_count_from_reranker} chunks as ranked now IDs.')
        chunk_ids_reranker = chunk_ids_rrf[0:chunk_count_from_reranker]

    logger.info(f'Final best chunk IDs: {chunk_ids_reranker}')        
    best_chunks = [chunks[chunk_id] for chunk_id in chunk_ids_reranker]
    result = format_result_string(context, query, product_type, best_chunks)
    logger.debug(f'RAG tool: search_policy_conditions: returning:\n{result}\n')

    return result



if __name__ == '__main__':

    """
    This script demonstrates the power of RFF RAG + llm re-ranker.

    The following is implemented for the RAG part:
      1. A FAISS index query retrieves most matching chunks using FAISS
      2. Query is also used for a keyword search using MB25.
      3. Reciprocal Rank Fusion is applied to merge the rankings meaningfully
      4. Highest ranked chunks are passed to a smaller model to pick the most
         relevant ones as RAG query result.
    """
    
    context = {'client': utils.get_client(config.AZ_ENDPOINT)}
    query = 'Is mijn auto verzekerd tegen schade bij diefstal en joy riden?'
    product_type = 'auto'
    ranked_count = 10
    search_policy_conditions(context, query, product_type)
    exit(0)
