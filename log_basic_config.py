import logging


logging.basicConfig(
    level=logging.WARNING,  # Standaard drempelwaarde voor de gehele applicatie
    format='[%(asctime)s %(filename)s %(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S %z'
)
