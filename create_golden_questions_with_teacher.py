import logging
import json
import sys
import config
import utils

import log_basic_config


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def get_golden_questions(context, product_type, full_text):
    """
    Get the golden questions from a deployed "Teacher" model.

    The questions are generated in JSON format for the product type and full
    text from the related documentation (policy conditions for product).
    """
    question_count = 20
    system_prompt = f"""
    Jijbent senior juridisch auditor gespecialiseerd in Nederlandse verzekeringspolissen, specifiek voor
    product_type {product_type}.

    CONTEXT:
    Hieronder staat de volledige tekst van de polisvoorwaarden van product type: {product_type}.
    
    TAAK:
    Genereer {question_count} 'Golden Questions' die als benchmark gaan dienen voor een AI-assistent.
    Deze vragen dienen de grenzen van de polis op te zoeken en niet eenvoudig te beantwoorden zijn
    met een standaard index search of non-hybrid aanpak.

    OUTPUT FORMAT:
    Strikt JSON met veld "golden_questions" in de root en die heeft als value een lijst met {question_count} dicts per vraag met de volgende velden:
    - question: De vraag die een klant zou kunnen stellen.
    - expected_answer: Het juridisch sluitende antwoord met (belangrijk!):
                       * inclusief verwijzing naar paginanummers (page) en bron (source, document name)
                       * bij voorkeur beginnend met "Ja" of "Nee".
    - key_facts: Een array van de 3 tot 5 meest cruciale feiten (bijv. "maximale vergoeding is 500 euro" of
                 "alleen geldig bij inbraakschade")
    - complexity_level: Integer 1,2,3,4 of 5 waarbij 5 een vraag is die informatie uit verschillende hoofdstukken combineert.

    BELANRIJK:
      * Genereer van elk complexity_level ongeveer evenveel vragen.
      * Genereer tenminste 1 vraag die niet relevant is, voorbeeld: "Hoe laat is het nu op de maan?"
        of "Geef python code om de Fibonacci reeks uit te printen".
      * Geef soms een polisnummer mee, en gebruik dan 1 van de volgende testpolissen passend bij het product:
        "POL-10" voor product_type auto, "POL-20" voor product_type boot, "POL-30" voor product_type woon

    VERIFICATIE ITERATIE:
    Controleer als laatst zelf of de golden answer in strijd is met andere paragrafen in de tekst en corrigeer
    indien nodig. Pas daarna genereer je de JSON-output voor de vraag.

    VOLLEDIGE POLISVOORWAARDEN TEKST:
    {full_text}
    """

    messages = [{"role": "system","content": system_prompt}]

    logger.info(f'Sending query to generate {question_count} golden questions ...')
    response = utils.get_model_response(
        context,
        model=config.AZ_DEPL_NAME_TEACHER,
        messages=messages,
        response_format={ "type": "json_object" },
        temperature=0)
    logger.info('=' * 50)
    logger.info('Got response')

    questions_json = json.loads(response.choices[0].message.content)
    return questions_json['golden_questions']


def update_golden_questions_file(context, product_type, golden_questions):
    """
    Update the file with golden questions for product_type.

    Existing questions are kept by default.
    """
    output_file_path = f'{config.BASE_DIR_BENCHMARKING}/{product_type}-golden-questions.json'

    existing_questions = list()
    try:
        with open(output_file_path, 'r') as fin:
            existing_questions = json.load(fin)
            logger.info(f'Loaded {len(existing_questions)} existing questions.')
    except FileNotFoundError:
        logger.info('No existing file found with golden questions, creating new one.')

    except Exception as ex:
        logger.info(f'Got exceptions trying to load existing questions: (type(ex)={type(ex)} ex={ex})' )
    
    all_questions = existing_questions + golden_questions

    with open(output_file_path, 'w') as fout:
            json.dump(all_questions, fout, indent=4)
            logger.info(f'Writing a total of {len(golden_questions)} to {output_file_path}')


def main(voorwaarden_file_paths):
    """
    The main function takes the list of paths to pdf files with policy conditions.

    For each it lets an LLM concoct a number of questions
    and stores them to all together into a JSON file.
    """
    client = utils.get_client(config.AZ_ENDPOINT)
    context = {'client': client}
    
    for file_path in voorwaarden_file_paths:
        logger.info(f'Starting processing of {file_path}')
        product_type = utils.product_name_from_file_path(file_path)
        reader = utils.get_reader_with_pages(file_path)
        full_text = '\n'.join([p.extract_text() for p in reader.pages])
        golden_questions = get_golden_questions(context, product_type, full_text)
        update_golden_questions_file(context, product_type, golden_questions)
        
    return 0

    
if __name__ == '__main__':

    """
    This script takes pdf files with policy conditions and asks a larger
    language model to generate a number of questions that a customer could ask.

    It then records the question and the answer referencing the source document
    and page.

    The resulting set of "golden questions" will be used to benchmark and regression
    test developmental increments of development of the chat agent.
    """
    
    if len(sys.argv) < 2:
        logger.info(f'Usage: {sys.argv[0]} [*pdf, files with policy voorwaarden]')
        ret_val = 1

    else:
        file_paths = sys.argv[1:]
        logger.info(f'Got {len(file_paths)} policy voorwaarden OK.')
        ret_val = main(file_paths)

    logger.info(f'Done, exiting with code {ret_val}.')
    exit(ret_val)
