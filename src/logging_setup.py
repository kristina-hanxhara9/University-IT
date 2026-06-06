# Logging helper. Each script calls get_logger() and uses log.info(...)
# which prints to the console AND saves to a file in output/logs/.

import logging
import os
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS_DIR = os.path.join(PROJECT_ROOT, "output", "logs")


def get_logger(script_path):
    os.makedirs(LOGS_DIR, exist_ok=True)
    script_name = os.path.basename(script_path).replace(".py", "")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(LOGS_DIR, f"{script_name}_{timestamp}.log")

    logger = logging.getLogger(script_name)
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    logger.info("=" * 60)
    logger.info(f"Run started: {script_name}")
    logger.info(f"Log file: {log_file}")
    logger.info("=" * 60)

    return logger