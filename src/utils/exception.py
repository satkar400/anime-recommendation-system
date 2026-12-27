"""Custom exception helpers with contextual logging."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

logger = logging.getLogger("anirec")


class CustomException(Exception):
    """Exception that includes source file/line context when available."""

    def __init__(self, error_message: object, error_detail: sys | None = None):
        detail = error_detail or sys
        _, _, tb = detail.exc_info()
        if tb:
            try:
                file_name = Path(tb.tb_frame.f_code.co_filename).resolve().relative_to(Path.cwd().resolve())
            except Exception:
                file_name = Path(tb.tb_frame.f_code.co_filename).name
            line_no = tb.tb_lineno
            message = f"Error occurred in script [{file_name}] at line [{line_no}]: {error_message}"
        else:
            message = str(error_message)
        super().__init__(message)
        # Log as error with traceback context when raised from an except block.
        logger.error(message, exc_info=tb is not None)
