"""Exécuter à la racine du projet avec python -m building_age."""

import argparse
from pathlib import Path

from .features import EVENTS, KEY, prepare, transform
from .model import predict_proba, train


def main():
    parser = argparse.ArgumentParser(description="Classification Landsat • Hack4Dev")
    commands = parser.add_subparsers(dest="action", required=True)
    for cmd in ["prepare", "train", "plots"]:
        commands.add_parser(cmd)
    predict = commands.add_parser("predict")
    predict.add_argument("parquet", type=Path)
    predict.add_argument("--city", choices=list(EVENTS), required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "train":
        train()
    elif args.action == "plots":
        from .figures import render

        render()
    else:
        pixels, audit = transform(args.parquet, args.city)
        probs = predict_proba(pixels)
        result = pixels[KEY].copy()
        result["age_class"] = probs.argmax(1) + 1
        for c in range(4):
            result[f"p{c + 1}"] = probs[:, c]
        Path("outputs").mkdir(exist_ok=True)
        dest = Path("outputs") / f"{args.city}_predictions.csv"
        result.to_csv(dest, index=False)
        print(
            dest,
            len(result),
            "pixels classés,",
            audit["excluded_pixels"],
            "pixels sans acquisition valide",
        )


if __name__ == "__main__":
    main()
