import logging
import os
import pprint
import pickle


logger = logging.getLogger(__name__)


class PersistentSessionManager:
    """
    An example of how a chat session can be made persisistent, so earlier
    conversations can be picked up.

    Note that in utils there is a function that summarises history.
    Such could be included here as well, not done in this demo.
    """
    def __init__(self, system_prompt='', storage_dir="sessions", max_history=10):
        self.storage_dir = storage_dir
        self.system_prompt = system_prompt
        self.max_history = max_history
        if not os.path.exists(storage_dir):
            os.makedirs(storage_dir)

    def _get_file_path(self, session_id):
        return os.path.join(self.storage_dir, f"{session_id}.pkl")

    def get_history(self, session_id):
        
        file_path = self._get_file_path(session_id)
        if session_id is not None and os.path.exists(file_path):
            with open(file_path, "rb") as f:
                return pickle.load(f)

        return [{"role": "system", "content": self.system_prompt}]

    def save_history(self, session_id, messages):

        if session_id is None:
            logger.info(f'Not saving history for session ID is None')
        else:
            file_path = self._get_file_path(session_id)
            with open(file_path, "wb") as f:
                pickle.dump(messages, f)
                logger.debug(f'Saved history, ({len(messages)} messages):\n:{pprint.pformat(messages)}')
