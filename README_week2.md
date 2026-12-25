# SkillMe Machine Learning — Week 2

## Compare Models and Learn from Mistakes

This deliverable uses only Python, NumPy, Matplotlib, scikit-learn, and joblib. It compares classical classifiers; it does not use or claim CNNs, MLPs, deep learning, or production deployment.

The Week 1 project folder was not present in the supplied workspace, so this self-contained Week 2 implementation recreates the exact requested Week 1 dataset split.

## 1. Week 1 data split

- Dataset: `sklearn.datasets.load_digits` — 1,797 images, each **8×8** (64 pixels).
- Split: `train_test_split(X, y, test_size=0.2, random_state=42)`.
- Training set: 1,437 images.
- Held-out test set: 360 images.
- All model and scaling choices use five-fold cross-validation on `X_train, y_train` only. The test set is reserved for the final selected model.

## 2. Five-fold model comparison

| Classifier | Mean five-fold CV accuracy | CV standard deviation |
|---|---:|---:|
| Logistic Regression (`max_iter=1000`) | 0.953363 (95.3363%) | 0.013181 |
| K-Nearest Neighbors | 0.983292 (98.3292%) | 0.008645 |
| SVC | **0.986082 (98.6082%)** | 0.006230 |
| Random Forest (`random_state=42`) | 0.973555 (97.3555%) | 0.007819 |

**Winner: SVC.** Logistic Regression converged without a convergence warning.

The comparison chart is saved as `04_cv_model_comparison.png` at 200 dpi with `bbox_inches="tight"`.

## 3. Scaling comparison

Both versions of the winning SVC were compared with five-fold cross-validation on the training set only:

| SVC configuration | Mean five-fold CV accuracy |
|---|---:|
| Without scaling | **0.986082 (98.6082%)** |
| `Pipeline([StandardScaler(), SVC(...)])` | 0.977732 (97.7732%) |

Scaling reduced the mean score, so the final small-digits configuration is **SVC without StandardScaler**. Its `probability=True` setting is enabled for Week 3 compatibility. The installed scikit-learn 1.9.0 emits a future-deprecation warning for this parameter; it is retained because this task explicitly requires it.

## 4. Final `load_digits` test evaluation

- Final held-out test accuracy: **0.986111 (98.6111%)**.
- Total errors: **5 out of 360** test images.
- Confusion matrix: `05_confusion_matrix.png`, created with `ConfusionMatrixDisplay.from_estimator`.
- Misclassified-image gallery: `06_misclassified_digits.png`, containing all five errors with red `Pred vs Actual` titles.

The first maximal directed off-diagonal confusion is **actual 5 predicted as 6**, with **1 occurrence**. This is not a unique overall lead: every individual directed off-diagonal error occurs once. When both directions are combined, **7↔9** and **8↔9** each account for two errors, so the report does not claim that 5 and 6 form a uniquely dominant pair.

Two honest explanations for the mistakes are:

1. Low-resolution 8×8 images lose fine strokes that distinguish similar handwritten shapes.
2. Class overlap and atypical writing styles can make an actual 5 resemble a predicted 6, especially when the training examples do not cover that variation.

## 5. Full-size MNIST experiment

This is a separate dataset from `load_digits`:

- Source: `fetch_openml("mnist_784", as_frame=False)` — **28×28** images (784 pixels).
- Preprocessing: every pixel divided by `255.0`.
- Clean split: 80% train / 20% held-out test, `random_state=42`, stratified by digit.
- Training subset: **10,000** images taken after the shuffled training split.
- Held-out test set: **14,000** images.
- Model: the winning **SVC** configuration, unscaled, with `probability=True`.
- Held-out MNIST test accuracy: **0.958857 (95.8857%)**.
- Target of at least 93% achieved: **yes**.

## 6. Saved-model verification and file size

The MNIST model is saved with `joblib.dump(mnist_model, "digit_model.joblib")` and reloaded with `joblib.load("digit_model.joblib")`.

- Saved file: `digit_model.joblib`.
- File size: **24,810,523 bytes (23.66 MiB)**.
- Reload result: **PASS — the model loads cleanly and predicts correctly**.
- Five reload predictions: **[7, 3, 1, 1, 2]**.
- Actual labels for those five test images: **[7, 3, 1, 1, 2]**.

Check this file size before any later GitHub push; do not commit it blindly. No GitHub action is part of this Week 2 run.

## 7. Reproduce

From this project folder:

```bash
python week2_model_comparison.py
```

The notebook `week2_model_comparison.ipynb` contains the equivalent workflow and captured printed outputs. The script changes its working directory to the project folder so all artifacts are saved beside the source files.
