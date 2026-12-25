'''
-------------------------------
LOGGING CODE
-------------------------------
'''

# Dependencies
import os
import logging
import sys
from datetime import datetime

#log format
log_str = "[%(asctime)s | %(levelname)s | %(filename)s:%(lineno)d | %(message)s]"

# create log directory (if not exists)
log_dir = os.path.join(os.getcwd(),'logs')
os.makedirs(log_dir,exist_ok=True)

# folder based on log dates
log_folder= os.path.join(log_dir,f"{datetime.now().strftime('%Y-%m-%d')}")
os.makedirs(log_folder,exist_ok=True)

# create logging file
log_file = os.path.join(log_folder,f"{datetime.now().strftime('%H:%M:%S')}.log")


# enter logging details

logging.basicConfig(
    level = logging.INFO,
    format =  log_str,
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler(sys.stdout)
    ],
    force=True
    )

logger = logging.getLogger("Anime-Recommendation-System")

logger.info("----- Logger Initiated -----")

# if __name__ =='__main__':
#     logger.info("Working Fine")