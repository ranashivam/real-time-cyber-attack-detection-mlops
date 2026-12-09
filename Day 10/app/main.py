
"""
Start the KServe model server for cyber-attack detection.
"""

import argparse

from kserve import ModelServer, logging
from kserve import model_server

from app.model import CyberAttackModel


# Start the KServe server and register the approved Autoencoder predictor.
def main():
    argument_parser = argparse.ArgumentParser(
        parents=[model_server.parser]
    )

    args, _ = argument_parser.parse_known_args()

    if args.configure_logging:
        logging.configure_logging(args.log_config_file)

    model = CyberAttackModel(args.model_name)

    ModelServer().start([model])


if __name__ == "__main__":
    main()
