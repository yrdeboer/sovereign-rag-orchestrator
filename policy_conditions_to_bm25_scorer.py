import logging
import sys
import pickle
import rank_bm25
import numpy as np

import utils
import rag


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def get_bm25_scorer(chunks):

    corpus = list()
    for d in chunks:
        text = d['content']
        corpus.append(utils.tokenize_custom(text))

    bm25 = rank_bm25.BM25Okapi(corpus)
    logger.info('Created bm25 scorer')
    return bm25


def main(file_paths):
    """
    For each file this function determines which product type we are looking.
    Then we load the chunks for that product, whichi are the same ofcourse as
    we used for the FAISS index, so we use the tools function that does the same.

    Then we pickle the resulting BM25 scorer and store it to disk.
    """
    for file_path in file_paths:

        product_type = utils.product_name_from_file_path(file_path)
        
        logger.info(f'Starting processing of {file_path} (product type {product_type})')
        _, chunks = rag.get_faiss_index_and_chunks(product_type)

        bm250kapi = get_bm25_scorer(chunks)

        out_file = utils.product_name_to_bm25_file_path(product_type)
        with open(out_file, 'wb') as fout:
            pickle.dump(bm250kapi, fout)
            logger.info(f'Wrote bm250kapi scorer to {out_file} OK')

    return 0

    
if __name__ == '__main__':
    """
    This script takes policy conditions files in pdf format
    and stores a BM25 scorer on disk.

    This is a keyword scorerer that will be used in conjunction with the
    FAISS indexer later on in a reciprocal ranked fusion scorer.
    """

    exit_code = 0
    if len(sys.argv) < 2:
        logger.info(f'Usage: {sys.argv[0]} [*pdf, files with policy conditions to store as BM25 scorer object for RAG]')
        exit_code = 1

    else:
        file_paths = sys.argv[1:]
        exit_code = main(file_paths)

    logger.info(f'Done, exiting with {exit_code}.')
    exit(exit_code)
