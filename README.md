# Week 1 — Your First Image Classifier with scikit-learn

## Files

- `week1_digits_classifier.ipynb` — notebook version, organized into six steps.
- `week1_digits_classifier.py` — equivalent standalone Python script.

## Dataset, model, and split

- **Dataset:** `sklearn.datasets.load_digits`, containing 1,797 grayscale images of size 8x8. This is scikit-learn's digits dataset, **not MNIST**.
- **Features and labels:** `X = digits.data` (each image flattened to 64 features) and `y = digits.target`.
- **Model:** `KNeighborsClassifier`, comparing `n_neighbors` values 1, 3, 5, and 9. Every classifier is fitted only on `X_train, y_train`; no optional baseline is included.
- **Exact split:** `train_test_split(X, y, test_size=0.2, random_state=42)`, producing 1,437 training samples and 360 test samples.

## Observed results

The script and all seven notebook code cells were executed successfully in fresh Python processes. The resulting test accuracies are:

| `n_neighbors` | Test accuracy |
|---:|---:|
| 1 | 0.977778 |
| 3 | 0.983333 |
| 5 | **0.986111** |
| 9 | 0.980556 |

**Best test accuracy: 0.986111 (98.6111%, or 355/360 correct), using `n_neighbors=5`.** The initial `n_neighbors=3` classifier scored 0.983333.

These values describe this fixed train/test comparison; they are not a claim about production performance or performance on other datasets.

## Run locally

Run the script:

```bash
python week1_digits_classifier.py
```

Or open `week1_digits_classifier.ipynb`, restart the kernel, and run all cells from top to bottom. The only direct imports are Matplotlib and scikit-learn; NumPy arrays are supplied by scikit-learn.

## Fresh-kernel verification checklist

- [ ] Restart the kernel and use **Run All**; all seven code cells finish without errors.
- [ ] The dataset output is `digits.images.shape: (1797, 8, 8)` and `digits.target[:10]: [0 1 2 3 4 5 6 7 8 9]`.
- [ ] The first 2x5 grid shows 10 grayscale images with labels 0 through 9 as titles.
- [ ] The split shapes are `X_train: (1437, 64)`, `X_test: (360, 64)`, `y_train: (1437,)`, and `y_test: (360,)`.
- [ ] The summary table matches the observed results above, with the best accuracy 0.986111 at `n_neighbors=5`.
- [ ] The second 2x5 grid shows the first 10 test images with `pred` versus `actual` titles; any incorrect prediction title is red.
