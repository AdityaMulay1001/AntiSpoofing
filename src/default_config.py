import os
import re
from datetime import datetime
import torch
from easydict import EasyDict as edict


def get_default_config():
    conf = edict()

    # ── Paths ──────────────────────────────────────────────────────────────
    conf.train_root_path = './datasets/RGB_Images'
    conf.snapshot_path   = './saved_models'
    conf.log_dir         = './saved_logs/jobs'

    # ── Data loader ────────────────────────────────────────────────────────
    conf.input_size  = [80, 80]
    conf.ft_width    = 10
    conf.ft_height   = 10

    # ── Model ──────────────────────────────────────────────────────────────
    conf.embedding_size = 128
    conf.num_classes    = 3
    conf.img_channel    = 3

    # ── Training ───────────────────────────────────────────────────────────
    conf.epochs           = 100
    conf.batch_size       = 32
    conf.lr               = 0.1
    conf.momentum         = 0.9
    conf.milestones       = [30, 60, 80]
    conf.gamma            = 0.1
    conf.ft_weight        = 0.1
    conf.board_loss_every = 50
    conf.save_every       = 10

    # ── Placeholders (filled by update_config) ─────────────────────────────
    conf.device      = None
    conf.devices     = None      # ← used by DataParallel
    conf.device_ids  = None
    conf.patch_info  = None
    conf.kernel_size = None
    conf.log_path    = None
    conf.job_name    = None      # ← used by _save_state
    conf.model_path  = None      # ← used by _save_state

    return conf


def update_config(args, conf):
    # ── Patch info ─────────────────────────────────────────────────────────
    conf.patch_info  = args.patch_info
    conf.kernel_size = (5,5)

    # ── Input size from patch name e.g. "1_80x80" → [80, 80] ──────────────
    try:
        hw = conf.patch_info.split('_')[-1]
        h, w = hw.split('x')
        conf.input_size = [int(h), int(w)]
    except Exception:
        conf.input_size = [80, 80]

    conf.ft_height = conf.input_size[0] // 8
    conf.ft_width  = conf.input_size[1] // 8

    # ── Device ─────────────────────────────────────────────────────────────
    if not torch.cuda.is_available() or args.device_ids == -1:
        conf.device     = torch.device('cpu')
        conf.device_ids = []
        conf.devices    = []             # DataParallel gets empty list → single CPU
    else:
        conf.device     = torch.device(f'cuda:{args.device_ids}')
        conf.device_ids = [args.device_ids]
        conf.devices    = [args.device_ids]   # DataParallel device list
    print(f"[INFO] Running on: {conf.device}")

    # ── Job name & model save path ──────────────────────────────────────────
    conf.job_name   = f'Anti_Spoofing_{conf.patch_info}'
    conf.model_path = os.path.join(conf.snapshot_path, conf.job_name)

    # ── Windows-safe log path ──────────────────────────────────────────────
    current_time  = datetime.now().strftime('%b%d_%H-%M-%S')
    raw_path      = os.path.join(conf.log_dir, conf.job_name, current_time)
    conf.log_path = re.sub(r'\s+', '_', raw_path)

    # Create dirs eagerly
    os.makedirs(conf.log_path,      exist_ok=True)
    os.makedirs(conf.model_path,    exist_ok=True)
    os.makedirs(conf.snapshot_path, exist_ok=True)

    print(f"[INFO] patch_info  : {conf.patch_info}")
    print(f"[INFO] input_size  : {conf.input_size}")
    print(f"[INFO] ft_size     : {conf.ft_height}x{conf.ft_width}")
    print(f"[INFO] train_path  : {conf.train_root_path}/{conf.patch_info}")
    print(f"[INFO] log_path    : {conf.log_path}")
    print(f"[INFO] model_path  : {conf.model_path}")

    return conf
