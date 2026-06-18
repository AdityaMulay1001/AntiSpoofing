import argparse
import os
from src.train_main import TrainMain
from src.default_config import get_default_config, update_config


def parse_args():
    parser = argparse.ArgumentParser(description='Silent Face Anti-Spoofing — Training')
    parser.add_argument('--device_ids', type=int, default=0,
                        help='GPU id to use. Use -1 for CPU.')
    parser.add_argument('--patch_info', type=str, default='1_80x80',
                        help='Patch folder name, e.g. 1_80x80')
    return parser.parse_args()


if __name__ == '__main__':
    args   = parse_args()
    conf   = get_default_config()          # ← get fresh config
    conf   = update_config(args, conf)     # ← apply args + fix log path

    print(f"[INFO] patch_info  : {conf.patch_info}")
    print(f"[INFO] log_path    : {conf.log_path}")
    print(f"[INFO] snapshot    : {conf.snapshot_path}")
    print(f"[INFO] device      : {conf.device}")

    trainer = TrainMain(conf)
    trainer.train_model()