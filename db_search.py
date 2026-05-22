import logging


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


POLIS_DB = {
    "POL-10": {"status": "Actief", "type": "Autoverzekering"},
    "POL-11": {"status": "Geroyeerd", "type": "Autoverzekering"},
    "POL-20": {"status": "Actief", "type": "Bootverzekering"},
    "POL-21": {"status": "Geroyeerd", "type": "Bootverzekering"},
    "POL-30": {"status": "Actief", "type": "Woonverzekering"},
    "POL-31": {"status": "Geroyeerd", "type": "Woonverzekering"},
}


def get_policy_status(policy_number):
    """
    Haalt de status van een polis op uit de interne database.

    Args:
      policy_number: string
    """
    logger.info(f"Tool call: system calls get_policy_status for policy: {policy_number}")
    status = POLIS_DB.get(policy_number)
    if status:
        ret_val = status
    else:
        ret_val = {"error": f"Polisnummer {policy_number} niet gevonden."}
    logger.info(f'   TOOL: Returning: {ret_val}')
    return ret_val
