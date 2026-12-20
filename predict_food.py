"""Recognise the food in one or more photos and estimate their calories.

Usage:
    python predict_food.py photo.jpg
    python predict_food.py photo.jpg --grams 250          # weigh your portion for a better estimate
    python predict_food.py breakfast.jpg lunch.jpg dinner.jpg   # meal log with a daily total
"""
import argparse
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import keras

from food_utils import build_feature_extractor, embed, estimate_calories, load_calorie_table, load_image


def main():
    p = argparse.ArgumentParser(description="Food recognition and calorie estimation")
    p.add_argument("images", nargs="+", help="image files")
    p.add_argument("--grams", type=float, default=None, help="portion weight in grams (default: typical serving)")
    p.add_argument("--model", default="models/food_classifier.keras", help="trained classifier head")
    p.add_argument("--calories", default="calories.csv", help="calorie reference table")
    args = p.parse_args()

    table = load_calorie_table(args.calories)
    class_names = list(table.index)
    extractor = build_feature_extractor()
    head = keras.models.load_model(args.model)

    images = np.stack([load_image(path) for path in args.images])
    feats = (embed(extractor, images) + embed(extractor, images, flip=True)) / 2  # mirror averaging
    probs = head.predict(feats, verbose=0)

    total = 0
    for path, pr in zip(args.images, probs):
        est = estimate_calories(pr, class_names, table, args.grams)
        total += est["kcal"]
        alts = ", ".join(f"{r['food']} {r['probability']:.0%}" for r in est["top"][1:])
        print(f"{os.path.basename(path)}: {est['food']} ({est['confidence']:.0%} sure) "
              f"-> about {est['kcal']} kcal for {est['portion_g']:.0f} g   [also possible: {alts}]")
    if len(args.images) > 1:
        print(f"Total: about {total} kcal")


if __name__ == "__main__":
    main()
