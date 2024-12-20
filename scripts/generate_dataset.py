#!/usr/bin/env python3
"""Generate a multimodal reasoning dataset using MM-DataForge."""

import argparse
import logging
import random

from mm_dataforge.generators import (
    AudioReasoningGenerator,
    SpatialReasoningGenerator,
    TemporalReasoningGenerator,
)
from mm_dataforge.quality import ConsistencyChecker, LLMJudge
from mm_dataforge.data import DatasetWriter
from mm_dataforge.utils import load_config, setup_logging

logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Generate multimodal reasoning dataset")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--output", default=None, help="Override output directory")
    p.add_argument("--n-spatial", type=int, default=None)
    p.add_argument("--n-temporal", type=int, default=None)
    p.add_argument("--n-audio", type=int, default=None)
    p.add_argument("--no-judge", action="store_true", help="Skip LLM judge")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def main():
    args = parse_args()
    setup_logging(args.log_level)
    cfg = load_config(args.config)

    random.seed(args.seed)

    gen_cfg = cfg.get("generation", {})
    n_spatial = args.n_spatial or gen_cfg.get("n_spatial", 2000)
    n_temporal = args.n_temporal or gen_cfg.get("n_temporal", 2000)
    n_audio = args.n_audio or gen_cfg.get("n_audio", 1000)

    out_dir = args.output or cfg.get("output", {}).get("dir", "./outputs/dataset")
    shard_size = cfg.get("output", {}).get("shard_size", 5000)

    qc_cfg = cfg.get("quality", {})
    checker = ConsistencyChecker(qc_cfg.get("consistency", {}))

    judge = None
    judge_cfg = qc_cfg.get("judge", {})
    if judge_cfg.get("enabled", False) and not args.no_judge:
        judge = LLMJudge(judge_cfg)
        logger.info(f"LLM judge enabled: {judge_cfg.get('provider')}/{judge_cfg.get('model')}")

    gen_cfgs = cfg.get("generators", {})
    spatial_gen = SpatialReasoningGenerator(gen_cfgs.get("spatial", {}))
    temporal_gen = TemporalReasoningGenerator(gen_cfgs.get("temporal", {}))
    audio_gen = AudioReasoningGenerator(gen_cfgs.get("audio", {}))

    with DatasetWriter(out_dir, shard_size=shard_size) as writer:
        # Spatial samples
        logger.info(f"Generating {n_spatial} spatial samples...")
        sources = [SpatialReasoningGenerator.make_synthetic_source(random.randint(2, 6))
                   for _ in range(n_spatial)]
        samples = spatial_gen.generate_batch(sources)
        samples = checker.filter(samples)
        if judge:
            samples = judge.filter(samples)
        writer.write_batch(samples)
        logger.info(f"  -> {len(samples)} spatial samples written")

        # Temporal samples
        logger.info(f"Generating {n_temporal} temporal samples...")
        sources = [TemporalReasoningGenerator.make_synthetic_source(random.randint(2, 5))
                   for _ in range(n_temporal)]
        samples = temporal_gen.generate_batch(sources)
        samples = checker.filter(samples)
        if judge:
            samples = judge.filter(samples)
        writer.write_batch(samples)
        logger.info(f"  -> {len(samples)} temporal samples written")

        # Audio samples
        logger.info(f"Generating {n_audio} audio samples...")
        sources = [AudioReasoningGenerator.make_synthetic_source(random.randint(2, 4))
                   for _ in range(n_audio)]
        samples = audio_gen.generate_batch(sources)
        samples = checker.filter(samples)
        if judge:
            samples = judge.filter(samples)
        writer.write_batch(samples)
        logger.info(f"  -> {len(samples)} audio samples written")

    logger.info(f"Dataset saved to {out_dir}")


if __name__ == "__main__":
    main()
