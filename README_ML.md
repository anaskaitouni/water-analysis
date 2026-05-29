# Water Potability Prediction — Random Forest from Scratch

A from-scratch implementation of a Decision Tree and Random Forest classifier to predict whether water is safe to drink, built using only NumPy and pandas (no scikit-learn for the model).

## Overview

This script trains a custom Random Forest on the [Water Potability dataset](https://www.kaggle.com/datasets/adityakadiwal/water-potability) and predicts whether a water sample is potable (`1`) or not (`0`).

## Dataset

**File:** `water_potability.csv`

| Column | Description |
|---|---|
| `ph` | pH level of the water |
| `Hardness` | Calcium and magnesium salt concentration |
| `Solids` | Total dissolved solids (ppm) |
| `Chloramines` | Chloramines concentration (ppm) |
| `Sulfate` | Sulfate concentration (mg/L) |
| `Conductivity` | Electrical conductivity (μS/cm) |
| `Organic_carbon` | Organic carbon content (ppm) |
| `Trihalomethanes` | Trihalomethanes concentration (μg/L) |
| `Turbidity` | Water turbidity (NTU) |
| `Potability` | Target label — `1` = potable, `0` = not potable |

## Model Architecture

### `Node`
A single node in a decision tree, storing the split feature, threshold, child nodes, and optionally a leaf value.

### `DecisionTree`
A binary decision tree built recursively using **information gain** (entropy-based) as the split criterion.

| Parameter | Default | Description |
|---|---|---|
| `min_samples_split` | `2` | Minimum samples required to split a node |
| `max_depth` | `100` | Maximum tree depth |
| `n_features` | `None` | Number of features to consider per split |

### `RandomForest`
An ensemble of `DecisionTree` classifiers trained on bootstrap samples, with majority-vote prediction.

| Parameter | Default | Description |
|---|---|---|
| `n_trees` | `10` | Number of trees in the forest |
| `max_depth` | `10` | Max depth per tree |
| `min_samples_split` | `2` | Min samples to split a node |
| `n_feature` | `None` | Features to consider per split |

## Usage

1. Place `water_potability.csv` in the same directory as the script.
2. Run the script:

```bash
python ML.py
```

The script will print the number of missing values per column, then output the model accuracy:

```
Accuracy: 0.XXXX
```

## Train / Test Split

| Split | Size |
|---|---|
| Train | 80% |
| Test | 20% (random state = 42) |

## Requirements

```
numpy
pandas
scikit-learn
```

Install with:

```bash
pip install numpy pandas scikit-learn
```

> **Note:** scikit-learn is imported but only used for `train_test_split`. The Decision Tree and Random Forest are implemented from scratch.

## Known Issue

The dataset contains missing values (visible from the `isnull().sum()` output). The script does not currently handle them — consider adding imputation (e.g. filling with column means) before training for better accuracy.
