# logger_config.py
import logging
from logging.handlers import RotatingFileHandler
import sys

LOG_FILE = "algo_trader.log"
LOG_LEVEL = logging.INFO

def setup_logger(name: str = "algo_trader") -> logging.Logger:
    logger = logging.getLogger(name)
    
    if logger.handlers:
        return logger
    
    logger.setLevel(LOG_LEVEL)
    
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(module)s.%(funcName)s | %(message)s"
    )
    
    file_handler = RotatingFileHandler(
        LOG_FILE, maxBytes=5*1024*1024, backupCount=5, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    console_handler = logging.StreamHandler(stream=sys.stderr)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    logger.propagate = False
    return logger
