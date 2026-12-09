import logging

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format=("%(active)s | " "%(levelname)s |" "%(name)s |" "%(message)s")
    )