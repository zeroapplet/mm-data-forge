#!/usr/bin/env python3
"""Evaluate quality metrics of a generated MM-DataForge dataset."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate dataset quality statistics")
    p.add_argument("data_dir", help="Path to JSONL dataset directory")
    p.add_argument("--modality", default=None, help="Filter by modality")
    p.add_argument("--output", default=None, help="Write JSON report to file")
    return p.parse_args()


def load_samples(data_dir: str, modality=None):
    samples = []
    for path in sorted(Path(data_dir).glob("*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if modality and item.get("modality") != modality:
                    continue
                samples.append(item)
    return samples


def compute_stats(samples):
    modality_counter = Counter(s.get("modality", "unknown") for s in samples)
    question_lengths = [len(s["question"].split()) for s in samples]
    has_choices = sum(1 for s in samples if s.get("choices"))
    scored = [s for s in samples if s.get("quality_score", -1) >= 0]
    avg_score = sum(s["quality_score"] for s in scored) / max(len(scored), 1)

    answer_dist = Counter(s["answer"] for s in samples)
    top_answers = dict(answer_dist.most_common(10))

    return {
        "total": len(samples),
        "by_modality": dict(modality_counter),
        "mcq_count": has_choices,
        "open_ended_count": len(samples) - has_choices,
        "question_length": {
            "mean": round(sum(question_lengths) / max(len(question_lengths), 1), 2),
            "min": min(question_lengths, default=0),
            "max": max(question_lengths, default=0),
        },
        "quality_scored": len(scored),
        "avg_quality_score": round(avg_score, 4),
        "top_answers": top_answers,
    }


def print_report(stats):
    print(f"\n{'='*50}")
    print(f"Dataset Quality Report")
    print(f"{'='*50}")
    print(f"Total samples:    {stats['total']}")
    print(f"MCQ samples:      {stats['mcq_count']}")
    print(f"Open-ended:       {stats['open_ended_count']}")
    print(f"\nBy modality:")
    for mod, cnt in stats["by_modality"].items():
        print(f"  {mod:15s}: {cnt}")
    print(f"\nQuestion length:  mean={stats['question_length']['mean']} "
          f"min={stats['question_length']['min']} max={stats['question_length']['max']}")
    if stats["quality_scored"] > 0:
        print(f"\nQuality scores ({stats['quality_scored']} samples scored):")
        print(f"  Average: {stats['avg_quality_score']}")
    print(f"\nTop answer labels: {stats['top_answers']}")
    print(f"{'='*50}\n")


def main():
    args = parse_args()
    samples = load_samples(args.data_dir, args.modality)
    if not samples:
        print("No samples found.")
        return
    stats = compute_stats(samples)
    print_report(stats)
    if args.output:
        with open(args.output, "w") as f:
            json.dump(stats, f, indent=2)
        print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()
