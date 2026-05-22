import logging
import pprint
import sys
import json
from openai.types.chat import ChatCompletionMessage

import config
import utils
import session_manager
import cost_tracker_module
import db_search
import rag


logger = logging.getLogger(__file__)
logger.setLevel(logging.INFO)


def internal_audit(user_prompt, messages, context, can_retry):
    """
    Before returning the agent response to the client we query a larger model
    to critically assess the candidate response and make changes if needed.

    This improves the quality of the reply.

    Returns boolean value, True means a retry is in order, False means no retry necessary.
    """

    logger.info(f'Running internal auditor with can_retry={can_retry}')
    
    feitelijke_tekst = ''
    for message in messages:
        if isinstance(message, dict):
            if message['role'] == 'tool' and message['name'] == 'search_policy_conditions':
                feitelijke_tekst += f'\n{message["content"]}'

    logger.info(f'Internal audit: found {len(feitelijke_tekst)} chars for feitelijke tekst')

    skip_feitelijke_tekst = False
    if len(feitelijke_tekst) == 0:
        skip_feitelijke_tekst = True
        
    if True:
        llm_response = messages[-1].content
        
        system_prompt = f"""
        Jij bent een interne auditor en jouw taak is om het voorgestelde antwoord van een AI-assistent
        (AI_ASSISTENT_ANTWOORD) op een user prompt (USER_PROMPT)
        """

        if not skip_feitelijke_tekst:
            system_prompt += f"""
            te vergelijken met de feitelijke tekst (FEITELIJKE_TEKST) van de AI-assisten
            """

        system_prompt += f"""
        en:
          1. fouten te corrigeren,
          2. en als dat niet mogelijk is ze te verwijderen uit het antwoord
        """

        if can_retry:
            system_prompt += f"""
          3. of de AI-assistent te sommeren het nogmaals te proberen.
            """

        system_prompt += f"""
        Fouten kunnen zijn:
        * Feitelijke onjuistheden
        * Foute interpretaties
        * Verkeerde verwijzingen bijvoorbeeld paginanummers
        * Irrelevante tool call
        * Tool call geformuleerd in de tekst ipv. via de tool calling interface, voorbeeld: '"query": "aquarium vorstschade"'
        * Ongelukkig gekozen RAG zoek queries

        Fouten die jij zelf corrigeert zijn:
        * Foute interpretaties
        * Verkeerde verwijzingen
        """

        if can_retry:
            system_prompt += f"""
        Sommeer de AI-assistent het nogmaals te proberen indien:
        * Er een irrelevante tool call is gedaan.
        * Er een voorgenomen tool call is beschreven in de tekst en uitgedrukt in code of json,
          voorbeeld "query": "aardbeving" in de gegenereerde tekst. De assistent dient hiervoor absoluut
          de tool calling interface te gebruiken en niet de message content.
        * Het goed mogelijk is dat andere, meer relevante, RAG zoek queries tot een beter resultaat leiden.
            """

        system_prompt += f"""
        Output format:
        * Formuleer je antwoord altijd strict in het JSON format zoals hieronder bij OUPTUT_JSON_FORMAT beschreven.
        
        USER_PROMPT: {user_prompt}
        AI_ASSISTENT_ANTWOORD: {llm_response}
        """
        if not skip_feitelijke_tekst:
            system_prompt += f"""
            FEITELIJKE_TEKST: {feitelijke_tekst}
            """

        system_prompt += f"""
        BELANRIJK:
         *Relevantie*: Als de user prompt een niet relevante vraag  bevat (die niet over dekkingen etc. gaat)
          en de AI-assistent weigert beleefd, dan is er geen correctie nodig.
          Als de AI-assistent de vraag desondanks beantwoordt, corrigeer dit dan zelf.

        OUTPUT_JSON_FORMAT:
        {{
          "correctie_nodig": "Ja of nee, naar gelang een correctie nodig was",
          "gecorrigeerde_antwoord": "Geef hier het gecorrigeerde correcte antwoord op de user prompt",
          "motivatie": "Leg hier uit waarom de correctie nodig was"
                """
        if can_retry:
            system_prompt += f"""
             " en, indien dat moet, waarom de AI-assistent het nogmaals moet proberen",
            "try_again": (boolean type) True indien de AI-assistent het nogmaals moet proberen, anders False
            """
        system_prompt += f"""
            }}
        """
        
        while True:
            response = utils.get_model_response(
                context,
                model=config.AZ_DEPL_NAME_INT_AUDITOR,
                messages=[{'role': 'system', 'content': system_prompt}],
                response_format={ "type": "json_object" },
                temperature=0
            )
           
            response_message = response.choices[0].message
            logger.info(f'Got response (of type {type(response_message.content)}):\n{response_message.content}')
    
            try:
                msg_json = json.loads(response_message.content)
                break
    
            except Exception as ex:
                logger.error(f'Got exception loading json from response. type(ex)={type(ex)} ex={ex}. Retrying.')

        try_again = msg_json.get('try_again', False) and can_retry

        if try_again:
            logger.info(f'Try again advised, updating history with auditor reply.')
            try_again_msg = 'Herzie je gedachtegang obv de volgende feed-back over '
            try_again_msg += 'jouw laatste antwoord: '
            try_again_msg += msg_json['motivatie']
            messages.append({'role':'developer', 'content':try_again_msg})
        
        elif 'ja' in msg_json['correctie_nodig'].lower():
            logger.info(f'Correction needed, replacing current answer with corrected answer.')

            try:
                replacement_answer = str(msg_json['gecorrigeerde_antwoord'])
                messages.append(ChatCompletionMessage(role='assistant', content=replacement_answer))
                logger.info(f'Appended replacement answer to messages as assistant role')
            except Exception as ex:
                msg = f'Got exception getting replacement answer. '
                msg += 'type(ex)={type(ex)} ex={ex}. '
                msg += 'Ignoring, but fix this, not replacing answer.'
                logger.error(msg)

        else:
            logger.info(f'No correction needed, not doing anything.')
        
        logger.info(f'Returning try_again={try_again}')
        return try_again


def run_stateful_agent(messages, user_prompt, context):
    """
    Run the agent with the provided user prompt.

    This function fetches the response from the model to the user prompt.
    This may include tool calls, which are then processed, including a demo "DB" lookup
    for policy status and a RAG call using RRF (FAISS index + MD25).

    Finally, a call to an internal auditor (another larger model) is done to
    see mitigate erroneous responses.

    Note: The pieces of code below could be part of a well-defined pipeline
          where also the internal auditor would be an element. That would
          be a good improvement beyond this demo.
    """
    messages.append({"role": "user","content": user_prompt})

    step = 1
    logger.info('Start agent session.')

    retry_count = 0
    max_retry_count = 1
    can_retry = True
    while can_retry:
    
        tool_calling_done = False
        while not tool_calling_done:
    
            try:
                logger.info(f'Sending to model (last message in list):\n{messages[-1]["content"]}\n')
            except Exception:
                logger.info(f'Sending to model (last message in list):\n{messages[-1]}\n')
    
            response = utils.get_model_response(
                context,
                model=config.AZ_DEPL_NAME_CHAT,
                messages=messages,
                tools=config.TOOLS,
                parallel_tool_calls=False,
                tool_choice='auto',
                temperature=0  # Boring but strict
            )
            logger.info('=' * 50)
            logger.info('Got response')
    
            response_message = response.choices[0].message
            messages.append(response_message)
            
            if response_message.content:
                logger.info(f'Gedachte:\n{response_message.content}')
            else:
                logger.warning('Gedachte: -- Missing!! --')
    
            tool_calls = response_message.tool_calls
            tool_calling_done = tool_calls is None
            logger.info(f'tool_calling_done={tool_calling_done}')
            if not tool_calling_done:
                for tool_call in tool_calls:
                    function_name = tool_call.function.name
                    function_args = json.loads(tool_call.function.arguments)
                    logger.info(f'Tool call: yes: {function_name} with arguments: {function_args}')
                    
                    # Routing
                    if function_name == "get_policy_status":
                        result = db_search.get_policy_status(function_args['policy_number'])
                    elif function_name == "search_policy_conditions":
                        result = rag.search_policy_conditions(context, function_args['query'], function_args['product_type'])
                    else:
                        result = {'error': 'onbekende tool'}
                        
                    messages.append({
                        "tool_call_id": tool_call.id,
                        "role": "tool",
                        "name": function_name,
                        "content": result if isinstance(result, str) else json.dumps(result) 
                    })
                    logger.info('Observation: Result tool call received')
        
        if config.USE_INTERNAL_AUDITOR:
            logger.info('Activating internal auditor ...')

            can_retry = retry_count <  max_retry_count
            needs_retry = internal_audit(user_prompt, messages, context, can_retry)
            can_retry = needs_retry and can_retry
            if can_retry:
                retry_count += 1

        else:
            logger.warning('Flag to use internal auditor False, skipping and breaking.')
            can_retry = False
    
    try:
        final_msg = messages[-1].content
        logger.info(f'Returning message:\n{final_msg}')
    except Exception as ex:
        logger.error(f'Got exception of type {type(ex)}: {ex}. Ignoring, but fix this!')
        logger.info(f'Last message:\n{messages[-1] if len(messages) > 0 else "not available"}')
        
    logger.info('Run stateful agent done')
    return messages


def run_user_prompt(user_prompt, context):
    """
    This function preps the session and calls the stateful agent with the user prompt.
    """
    try:
        client = context['client']
    except KeyError:
        client = utils.get_client(config.AZ_ENDPOINT)
        context['client'] = client

    session_id = context.get('session_id', None)

    system_prompt = """
    Je bent een Senior en hulpvaardige FBTO Analist en werkt strict volgens onderstaand protocol:
    
    PROTOCOL EN OUTPUT FORMAT (TEXT vs. TOOL CALLING):
    1. Analyseer de vraag en focus daarbij op eerdere:
       * vragen
       * gedachtes
       * resultaten van tool calling
       * sommaties om eerdere antwoordenten te herzien
    2. Formuleer altijd eerst bondig een "Gedachte" (thought/reasoning): heb je al voldoende informatie om de vraag te beantwoorden of is er (weer) een tool call nodig, welke?
    3. Indien je het eindantwoord kunt geven, formuleer dat dan direct, maar geef nooit antwoord over dekkingen zonder de polisvoorwaarden te raadplegen.
    4. Als je besloten hebt een tool function call te doen hou je dan strict aan het volgende:
       * Je initieert maximaal 1 tool function call per keer.
       * Neem nooit de tool call in de tekst op als JSON-code in plaats van via de tool calling interface. Dit is expliciet niet toegestaan.
         Roep de tool correct aan om de polisgegevens of polisvoorwaardeninformatie op te vragen."

    BELANGRIJK:
    * Beantwoord alleen relevante verzekeringsvragen, indien een vraag niet relevant is (bijv. als het niet gaat over
      een polis of dekking etc), weiger dan beleefd de vraag en licht dat toe.
    * Begin je eindantwoord bij voorkeur met "Ja" of "Nee".
    * In het geval een opsomming van mitsen, maren of uitsluitingen van toepassing is, benoem die dan volledig
    * RAG tool calls resulteren in een paar relevante tekstfragmenten (chunks) uit de polisvoorwaarden, elke chunk is gedelimiteerd,
      voorbeeld: "<begin chunk pagina nr 4>" voor een chunk dat begint op pagina nr 4 en "<einde chunk>" voor het einde vd chunk.
    *  Als je antwoord gebaseerd is op chunks, dan:
         * Bron: Verwijs altijd naar de bron, dit staat gemarkeerd, voorbeeld: "Bron: auto.pdf"
         * Pagina nummer: Verwijs altijd naar het betreffende paginanummer, deze staan aangeven met
           delimiters, voorbeeld: "<begin pagina nr: 18>" of "<einde pagina nr: 8>", zo niet, val dan terug op de "pagina nr" uit de chunk delimiter.
         * Verwijs altijd naar artikelnummers en lidnummers van de polisvoorwaarden indien die in chunk staan.
    * Als de RAG tool geen chunks geeft met passende informatie, overweeg het dan nogmaals te proberen met aangepaste zoektermen.
    * Als een polis de status 'Geroyeerd' heeft, stop dan direct met zoeken in de voorwaarden en informeer de klant.
    * Als een polisnummer niet expliciet is genoemd ga er dan altijd van uit dat de polis actief is en benoem dat.
    * Neem nooit een tool call in de tekst op als JSON-code in plaats van via de tool calling interface. Dit is expliciet niet toegestaan.
      Roep de tool correct aan om de polisgegevens of polisvoorwaardeninformatie op te vragen."
    """

    # Initialiseer de manager
    sessionmanager = session_manager.PersistentSessionManager(system_prompt=system_prompt, max_history=6)

    messages = sessionmanager.get_history(session_id)
    messages = run_stateful_agent(messages, user_prompt, context)

    if len(messages) > 10:
        messages = utils.summarise_history(client, messages)
    
    sessionmanager.save_history(session_id, messages)

    return messages[-1].content


def main(user_prompt, session_id):

    cost_tracker = cost_tracker_module.CostTracker()
    context = {'session_id': session_id, 'cost_tracker': cost_tracker}
    run_user_prompt(user_prompt, context)
    logger.info(f'Main done, total cost today now: {cost_tracker.today_cost:.4f} euro.')
    return 0
    
if __name__ == '__main__':

    """
    This script is a demo for how to setup a chat agent using tools.

    It works and demos the following:
    - Starts with a user prompt and optionally a session ID
    - If a session ID is given, any chat history is retrieved
    - The model is instructed:
      * With system prompt to be a helpful ensurance agent
      * With a set of tools if it requires more information like user policy status/conditions
      * And the user prompt
    - Tool calls are done if required by the model
      * A policy status look up (would be DB lookup)
      * A RAG call using Reciprocal Ranked Fusion on the policy conditions
    - Before the response is returned an "internal audit" is done by a larger
      model that review the response and makes corrections if needed.
    - Finally, the session history is summarised (if too long)
      and saved for this sessionID (if given) for later continuation.
    - Final response printed to screen.
    """
    
    if len(sys.argv) < 3:
        logger.info(f'Usage: {sys.argv[0]} [user prompt] <session-id>')
        exit_code = 1
    else:
        user_prompt = sys.argv[1]
        if len(sys.argv) == 3:
            session_id = sys.argv[2]
            if session_id.lower() == 'none':
                session_id = None
        else:
            session_id = None
        logger.info(f'Accepted input arguments, going forward with session ID {session_id}')
        exit_code = main(user_prompt, session_id)
    
    logger.info(f'Done, exiting with exit code {exit_code}.')
    exit(exit_code)
