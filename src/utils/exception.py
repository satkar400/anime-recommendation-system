'''
-------------------------------
EXCEPTION HANDLING
-------------------------------
'''

# Dependenceies
import sys
from .logging import logger
from pathlib import Path

# Custom Exception Class
class CustomException(Exception):

  # Extracting error details from sys
  def __init__(self, error_message, error_detail: sys):
    _, _, tb = error_detail.exc_info()

    if tb:
      file_name = Path(tb.tb_frame.f_code.co_filename).relative_to(Path.cwd())
      line_no = tb.tb_lineno
      message = (
          f"Error occurred in script [{file_name}] "
          f"at line [{line_no}] : {error_message}"
          )
    else:
      message = str(error_message)

    # Passing the "message" to parent class (Exception)
    super().__init__(message)
    logger.info(message)


logger.info("----- Custom Exception Initiated -----")


# To run the file : python -m src.utils.exception
# if __name__ == '__main__':
#     try :
#        a = 0
#        c = 5/a
#     except Exception as e:
#        raise CustomException(e,sys)