"""Train the width-128 f9 ablations from scratch.

New run: python -m VAE.flow.train_f9_small
Cached run: python -m VAE.flow.train_f9_small --noaug-precompute --benchmark-first 100
Real keys only: python -m VAE.flow.train_f9_small --noaug-precompute --no-local-null --benchmark-first 100
Local descriptors only: python -m VAE.flow.train_f9_small --noaug-precompute --local-only --benchmark-first 100
Resume:  python -m VAE.flow.train_f9_small --resume runs/flow/f9/small/last.pt
"""

import argparse
from pathlib import Path

import torch

from VAE.flow.train_e2e import parse_args as parse_e2e_args, run


def parse_args(argv=None):
    # Halve the DiT width at fixed 32 channels/head and 4x FFN expansion.
    # Keep all 16 blocks, the reference CNN and the local feature width.
    args = parse_e2e_args(f9=True, argv=[
        "--from-scratch", "--d-model", "128", "--heads", "4", "--ffn", "512",
    ])
    args.output = "runs/flow/f9/small"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("data", "vae", "device", "latent_cache"):
        parser.add_argument("--" + name.replace("_", "-"), default=getattr(args, name))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", default=args.output, help="new run directory (default: %(default)s)")
    mode.add_argument("--resume", default="", help="continue a full width-128 scratch checkpoint in place")
    parser.add_argument("--noaug-precompute", action="store_true",
                        help="disable pseudo-writer augmentation and cache all training latents on CUDA")
    parser.add_argument("--no-local-null", action="store_true",
                        help="normalize local attention over real reference cells only, keeping CFG unchanged")
    parser.add_argument("--local-only", action="store_true",
                        help="use only 16 descriptors per pair, no local null or extra dropout")
    diag = parser.add_mutually_exclusive_group()
    diag.add_argument("--bench-steps", type=int, default=0)
    diag.add_argument("--benchmark-first", type=int, default=argparse.SUPPRESS, metavar="N",
                      help="time N steps on a disposable copy, then start training from step zero")
    diag.add_argument("--overfit-steps", type=int, default=0)
    parser.parse_args(argv, namespace=args)
    if hasattr(args, "benchmark_first") and (args.benchmark_first <= 0 or args.resume):
        parser.error("--benchmark-first requires a positive step count and a fresh run")
    default_output = args.output == parser.get_default("output")
    if vars(args).pop("noaug_precompute"):
        if args.resume or args.overfit_steps or torch.device(args.device).type != "cuda":
            parser.error("--noaug-precompute requires a fresh CUDA run or benchmark")
        args.p_aug = 0.0
        args.gpu_cache = True
        if default_output:
            args.output = "runs/flow/f9/small-noaug"
    if args.local_only:
        if args.resume:
            parser.error("omit --local-only on resume, the checkpoint supplies the architecture")
        args.no_local_null = True
        args.local_dropout = 0.0
        if default_output:
            args.output += "-local16-only"
    elif args.no_local_null:
        if args.resume:
            parser.error("omit --no-local-null on resume, the checkpoint supplies the architecture")
        if default_output:
            args.output += "-no-local-null"
    if args.resume:
        if args.bench_steps or args.overfit_steps:
            parser.error("diagnostics do not restore training state, omit --resume")
        # The shared trainer restores its architecture from the checkpoint. Check
        # metadata before it can silently switch back to the full-width experiment.
        ck = torch.load(args.resume, map_location="meta", weights_only=True, mmap=True)
        required = {"model", "ema", "optimizer", "step", "latent_stats", "train_config", "flow_config"}
        if not required.issubset(ck):
            parser.error("--resume requires a full training checkpoint")
        train, flow = ck["train_config"], ck["flow_config"]
        if train.get("no_local_null", False) != flow.get("no_local_null", False):
            parser.error("inconsistent local attention configuration")
        args.no_local_null = flow.get("no_local_null", False)
        args.local_only = flow.get("local_only", False)
        if (args.local_only != train.get("local_only", False)
                or (args.local_only and (not args.no_local_null or train.get("local_dropout") != 0))):
            parser.error("inconsistent local-only checkpoint")
        if args.local_only:
            args.local_dropout = 0.0
        if not train.get("f9_scratch") or train.get("f9_init") or not flow.get("paired_local"):
            parser.error("--resume requires f9 trained from scratch")
        for field in ("depth", "d_model", "heads", "ffn", "time_dim", "ref_hidden", "ref_blocks"):
            if train.get(field) != getattr(args, field) or flow.get(field) != getattr(args, field):
                parser.error(f"incompatible f9-small checkpoint: {field}")
        args.f9_scratch = False  # run() restores the saved training config and optimizer.
        args.output = str(Path(args.resume).parent)
    return args


if __name__ == "__main__":
    run(parse_args())
