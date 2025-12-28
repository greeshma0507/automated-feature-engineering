import json
import os
from datetime import datetime

class ExperimentLogger:
    def __init__(self, log_dir="experiments"):
        os.makedirs(log_dir, exist_ok=True)
        self.log_file = os.path.join(log_dir, "experiments.json")

        if not os.path.exists(self.log_file):
            with open(self.log_file, "w") as f:
                json.dump([], f)

    def log(self, config, model_name, metrics):
        experiment = {
            "timestamp": datetime.utcnow().isoformat(),
            "model": model_name,
            "config": config,
            "metrics": metrics,
        }

        with open(self.log_file, "r") as f:
            data = json.load(f)

        data.append(experiment)

        with open(self.log_file, "w") as f:
            json.dump(data, f, indent=2)
