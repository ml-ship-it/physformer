from __future__ import annotations

import argparse
import os
import sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from physformer.data import build_dataloaders
from physformer.models import build_model
from physformer.engine import PhysFormerTrainer
from physformer.utils import load_config, seed_everything


def main():
    parser = argparse.ArgumentParser(description="Evaluate PhysFormer")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args()

    config = load_config(args.config)
    seed_everything(int(config.get("seed", 42)))
    dataloaders = build_dataloaders(config)
    model = build_model(config)
    device = torch.device("cuda" if torch.cuda.is_available() and config.get("device", "cuda") != "cpu" else "cpu")
    trainer = PhysFormerTrainer(model=model, dataloaders=dataloaders, config=config, device=device)
    print(trainer.evaluate(split=args.split))


if __name__ == "__main__":
    main()
