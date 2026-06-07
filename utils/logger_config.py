import logging

LOG_FILE_NAME = "../../../data/00/pipeline.log"
#LOG_FILE_NAME = "pipeline.log"

def setup_console_logger():
    logger = logging.getLogger("console_logger")
    logger.setLevel(logging.INFO)

    # console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    # format
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger

def setup_file_logger(log_file_name="unit_test.log"):
    logger = logging.getLogger("file_logger")
    logger.setLevel(logging.INFO)

    fh = logging.FileHandler(LOG_FILE_NAME)
    fh.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger

def setup_logger():
    logger = logging.getLogger("pipeline")
    logger.setLevel(logging.DEBUG)

    # file handler (all logs)
    fh = logging.FileHandler(LOG_FILE_NAME)
    fh.setLevel(logging.DEBUG)

    # console handler (only important logs)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s"
    )

    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)

    # usage:
    # logger.debug("Debug → file only")
    # logger.info("Info → file + console")

    return logger
