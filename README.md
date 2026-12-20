# Food Recognition and Calorie Estimation

Recognises food in photos with a pretrained CNN (transfer learning with MobileNetV2) and estimates calories from sourced nutrition data, so users can log meals and track daily intake.

![Calorie estimates](images/calorie_estimates.png)

## Dataset

[food-MNIST](https://github.com/srohit0/food_mnist): **10 classes from Food-101** (apple pie, baby back ribs, baklava, beef carpaccio, beef tartare, beet salad, beignets, bibimbap, bread pudding, breakfast burrito), 500 photos each, with Food-101's official split of 3,750 training and 1,250 human-checked test photos. The notebook downloads it automatically.

**Calories:** [`calories.csv`](calories.csv) gives kcal per 100 g and a typical serving for each food, with a source link for every value (mostly USDA FoodData Central entries).

![Calories per serving](images/calories_per_serving.png)

## Approach

1. **Baseline:** HOG + colour histogram features with an RBF SVM
2. **Transfer learning:** MobileNetV2 pretrained on ImageNet turns each 224 x 224 photo into 1,280 features; a small neural network (dropout, 256 hidden units) classifies the food. Test photos are also mirrored and the features averaged.
3. **Calorie estimate:** kcal per 100 g of the recognised food x portion weight (typical serving, or grams entered by the user), plus a probability-weighted estimate over the top 3 foods
4. **Evaluation:** accuracy, top-3 accuracy, confusion matrix, mistakes, and the calorie error caused by misrecognition

## Results

| Model | Test accuracy |
|---|---|
| HOG + colour histogram + SVM | 32.1% |
| MobileNetV2 features + logistic regression | 77.9% |
| **MobileNetV2 features + neural network (final)** | **79.4%** (top-3: 95.5%) |

![Model comparison](images/model_comparison.png)

**Calorie estimate (typical serving, 1,250 test photos):**

| Estimate | Mean abs. error | Within 10% of actual |
|---|---|---|
| **Predicted food (top 1)** | **18 kcal** | **88%** |
| Probability-weighted (top 3) | 21 kcal | 81% |
| No model (average of all foods) | 87 kcal | 50% |

![Calorie error](images/calorie_error.png)

The hardest foods are apple pie and bread pudding, which look alike, and baklava vs beignets.

![Confusion matrix](images/confusion_matrix.png)

## Project structure

```
Food-Calorie-Estimation/
├── Food_Recognition_Calories.ipynb   # full analysis with outputs
├── predict_food.py                   # command-line food recognition + calories
├── food_utils.py                     # feature extractor, image loading, calorie estimation
├── calories.csv                      # kcal per 100 g, typical serving, sources
├── models/food_classifier.keras      # trained classifier
├── images/                           # charts used in this README
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/d3vr1j/Food-Calorie-Estimation.git
cd Food-Calorie-Estimation
pip install -r requirements.txt
```

**Notebook:** run `jupyter notebook Food_Recognition_Calories.ipynb` and run all cells (a few minutes on a laptop CPU). The photos (via `git clone`) and the pretrained MobileNetV2 weights download automatically.

**Command line** (uses the trained model in `models/`):

```bash
python predict_food.py photo.jpg                       # typical serving
python predict_food.py photo.jpg --grams 250           # your weighed portion
python predict_food.py breakfast.jpg lunch.jpg dinner.jpg   # meal log with a daily total
```

Example output:

```
1000920.jpg: breakfast_burrito (100% sure) -> about 302 kcal for 109 g
1001113.jpg: bibimbap (99% sure) -> about 584 kcal for 400 g
1028777.jpg: baklava (92% sure) -> about 343 kcal for 78 g
Total: about 1229 kcal
```

## Limitations and next steps

- **Portion size is the biggest unknown:** a single photo can't weigh food. Entering grams, or estimating volume with a reference object or depth camera, would improve calorie estimates the most.
- Calorie values are typical figures; real dishes vary with recipe and preparation.
- Only 10 foods: training on all 101 Food-101 classes and fine-tuning the CNN on a GPU would cover far more meals.
- Calorie estimates are for general tracking only, not medical or dietary advice.

## Tech stack

Python, TensorFlow/Keras (MobileNetV2), scikit-learn, scikit-image, OpenCV, pandas, Matplotlib, Jupyter
