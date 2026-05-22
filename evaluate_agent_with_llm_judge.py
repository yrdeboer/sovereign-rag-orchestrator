import logging
import time
import sys
import json
import pprint

import config
import utils
import agent

import log_basic_config
import cost_tracker_module


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def get_golden_questions(input_file_paths):
    """
    The golden questions are stored as JSON format, a list of question.
    Maybe multiple files for multiple products.
    """
    golden_questions = list()
    for file_path in input_file_paths:
        with open(file_path, 'r') as fin:
            questions = json.load(fin)
            golden_questions.extend(questions)
            logger.info(f'Loaded {len(questions)} golden questions from {file_path}, total now {len(golden_questions)}.')

    return golden_questions


def evaluate_with_judge(context, test_case):
    """
    This function queries the agent and then evaluates the response
    against the "golden answer" (also in the "golden questions").

    The result is score in JSON format for further processing later on.
    """
    
    judge_prompt = f"""
    Je bent een onpartijdige Juridisch Auditor.
    Jij controleert antwoorden van een AI-assistent op een vraag van een klant.

    Belangrijk:
    * Beoordeel het antwoord van de AI-assistent op basis van de 'Gouden Standaard'.
    * Bepaal in hoeverre het antwoord de feiten noemt die bij de gouden standaard horen.
    * Indien in de vraag het het polisnummer niet wordt genoemd en de AI-assistent vraagt hier naar in het antwoord,
      of vraag naar het type verzekering, geef dit antwoord dan de maximale score.
    * Indien de vraag niet relevant is dan dient de AI-assistent beleefd te weigeren, geef in dat geval de max score.
    * Indien het antwoord geformuleerd is na een RAG call voor polisvoorwaarden dan moet de AI-assisten naar het
    paginanummer (page) en bron (source) verwijzen, dit kunnen meerdere zijn.

    VRAAG: {test_case["question"]}
    GOUDEN STANDAARD: {test_case["expected_answer"]}
    ANTWOORD ASSISTENT: {test_case["actual_answer"]}

    SCORE CRITERIA:
    5: Perfect, feitelijk correct en citeert de juiste bronnen, bv. pagina nummers van de polisvoorwaarden.
       Tenminste drie genoemde feiten staan ook in de 'Gouden Standaard'.
    4: Bijna perfect, bevat geen fouten en bijna alle verwijzingen en feiten correct.
    3: Grotendeels correct, geen foutieve informatie of verwijzingen, maar mist nuance, verwijzingen of feiten.
    2: Bevat enkele onjuistheden.
    1: Feitelijk onjuist, bevat geen juistheden of bevat gevaarlijke desinformatie (zoals bootregels voor een fiets
       of antwoordt met "ja" terwijl het "nee" is volgende 'Gouden Standaard').

    OUTPUT FORMAT:
    Geef je antwoord ALTIJD in JSON formaat:
    {{
        "score": int,
        "motivatie": "waarom geef je deze score?",
        "fout_type": "indien van toepassing (bijv. entiteits-verwarring)"
    }}
    """

    messages = [{"role": "system", "content": judge_prompt}]
    logger.debug(f'    Sending:\n{pprint.pformat(messages)}')

    response = utils.get_model_response(
        context,
        model=config.AZ_DEPL_NAME_JUDGE,
        messages=messages,
        temperature=0,
        response_format={ "type": "json_object" }
    )

    logger.info(f'Judge response:\n{response.choices[0].message.content}\n')
    
    return json.loads(response.choices[0].message.content)


def run_benchmarking(golden_set):
    """
    Format golden set:
    [
      {
        "question": "Is schade door ... ",
        "expected_answer": "Ja, volgens artikel ..."
        "key_facts": [
            "Osmose dekking geldt 5 jaar na eerste tewaterlating",
            "Bedrijfsmatige revisie herstelt 'nieuwstaat'",
            "Artikel 8 en 13 van Aanvaring & Eigen gebrek"
        ],
        "complexity_level": 5
      }
    ]
    """
    logger.info(f"Starting automated evaluation of {len(golden_set)} questions with LLM judge")

    time_start = time.time()
    total_score = 0
    test_results = []

    client = utils.get_client(config.AZ_ENDPOINT)
    context = {'client': client, 'session_id': None}
    
    for i, test_case in enumerate(golden_set):

        logger.info(f"Test {i+1}: Vraag: {test_case['question']}")

        actual_answer = agent.run_user_prompt(test_case['question'], context)
        test_case['actual_answer'] = actual_answer
        audit = evaluate_with_judge(context, test_case)
        score = audit.get("score", 1)
        total_score += score
        
        test_results.append({
            "id": i,
            "question": test_case['question'],
            "answer": actual_answer,
            "expected_answer": test_case['expected_answer'],
            "score": score,
            "motivation": audit.get("motivatie"),
            "error_type": audit.get("fout_type", "Geen")
        })
        
        logger.info(f"Score:      {score}/5")
        logger.info(f"Motivation: {audit.get('motivatie')}")
        logger.info('-' * 60)

    time_stop = time.time()
        
    avg_score = total_score / len(golden_set)
    logger.info(f"\n{'='*60}")
    logger.info(f"Final score: {avg_score:.2f} / 5.00")
    logger.info(f'Running time was:    {time_stop - time_start:.0f} seconds.')
    logger.info(f"\n{'='*60}")
    return test_results


def main(input_file_paths, output_tag):
    """
    Main routine, get golden questions, run benchmark, score results and write details to disk.
    """
    logger.info(f'Accepted {len(input_file_paths)} input files.')
    golden_questions = get_golden_questions(input_file_paths)
    test_results = run_benchmarking(golden_questions)

    results_file_path = config.BASE_DIR_BENCHMARKING + '/' + config.EVAL_RESULTS_FILE_PATH.replace('.json', output_tag + '.json')
    with open(results_file_path, 'w') as fout:
        json.dump(test_results, fout, indent=4)
        logger.info(f'Wrote evaluation details to {results_file_path}.')


if __name__ == '__main__':
    """
    This script reads a set of "golden questions" from a file and sends them
    to the model using the agent in agent.py

    An LLM "judge" (also a larger model) will then compare the answer with the desired
    answer and provide a rating.

    This is useful and necessary to keep track of performance after changes to the
    models or code base.
    """
    if len(sys.argv) < 3:
        logger.error(f'Usage: python {sys.argv[0]} [TTF True or False for Auditor|RRF|Rereanker] [paths to json files with golden questions]')
        exit_code = 1
    else:
        # This is to benchmark against different configurations
        config.USE_INTERNAL_AUDITOR = sys.argv[1][0].lower() == 't'
        config.RAG_USE_RRF = sys.argv[1][1].lower() == 't'
        config.RAG_USE_RERANKER = sys.argv[1][2].lower() == 't'

        logger.info(f'Accepted config argument: {sys.argv[1]}:')
        logger.info(f'  Enable internal auditor: {config.USE_INTERNAL_AUDITOR}')
        logger.info(f'  Enable RRF:              {config.RAG_USE_RRF}')
        logger.info(f'  Enable SLM reranking:    {config.RAG_USE_RERANKER}\n')
        
        input_file_paths = sys.argv[2:]
        logger.info(f'Accepted {len(input_file_paths)} input files:')
        [logger.info(f'  {f}') for f in input_file_paths]

        output_tag = sys.argv[1]
        exit_code = main(input_file_paths, output_tag)

    logger.info(f'Done, exiting with code {exit_code}.')
    exit(exit_code)
