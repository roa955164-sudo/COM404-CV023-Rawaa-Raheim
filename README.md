# COM404 — CV-023: Cat vs Dog with HOG vs Fine-Tuned CNN

**Student:** Rawaa Raheim Abbas Hassan Al-Abadi  
**Course / ID:** COM404 — CV-023

## Problem
Binary image classification comparing hand-crafted HOG features + LinearSVC against a fine-tuned CNN (ResNet18) on cat vs. dog images.

## Dataset & Source
- Dataset: Cats vs Dogs (e.g., Kaggle / TensorFlow Datasets `cats_vs_dogs`)
- Link: https://www.tensorflow.org/datasets/catalog/cats_vs_dogs
- Expected folder layout: `data/cat/` and `data/dog/`

## How to Run
```bash
pip install -r requirements.txt
python src/cv023_benchmark.py --data-dir ./data --max-per-class 1500 --out results/results_cv023.json
python src/plot_results.py --results results/results_cv023.json --out-dir results/
