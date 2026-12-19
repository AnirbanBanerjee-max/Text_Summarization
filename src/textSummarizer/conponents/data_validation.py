import os
from textSummarizer.logging import logger
from textSummarizer.entity import DataValidationConfig

class DataValiadtion:
    def __init__(self, config: DataValidationConfig):
        self.config = config


    
    def validate_all_files_exist(self)-> bool:
        try:
            dataset_dir = os.path.join("artifacts", "data_ingestion", "samsum_dataset")
            if not os.path.isdir(dataset_dir):
                validation_status = False
                missing = list(self.config.ALL_REQUIRED_FILES)
            else:
                all_files = set(os.listdir(dataset_dir))
                missing = [f for f in self.config.ALL_REQUIRED_FILES if f not in all_files]
                validation_status = len(missing) == 0

            with open(self.config.STATUS_FILE, 'w') as f:
                if validation_status:
                    f.write(f"Validation status: True\nAll required files present: {self.config.ALL_REQUIRED_FILES}")
                else:
                    f.write(f"Validation status: False\nMissing files: {missing}")

            logger.info(f"Data validation status: {validation_status}")
            return validation_status
        
        except Exception as e:
            raise e
