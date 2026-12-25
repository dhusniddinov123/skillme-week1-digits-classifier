# %% [markdown]
# # SkillMe Machine Learning — Week 2
# ## Compare Models and Learn from Mistakes
#
# This notebook/script compares four classical scikit-learn classifiers on the
# Week 1 `load_digits` dataset (8×8 images), selects a model using only
# training-set cross-validation, inspects its held-out mistakes, and then trains
# the same model type on a 10,000-image subset of full-size MNIST (28×28).
#
# The small digits test set is not used for model or scaling selection.

# %%
from pathlib import Path
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.datasets import fetch_openml, load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Run from the project folder in both script and notebook contexts.
if "__file__" in globals():
    PROJECT_DIR = Path(__file__).resolve().parent
else:
    PROJECT_DIR = Path.cwd().resolve()
os.chdir(PROJECT_DIR)

RANDOM_STATE = 42
CV_FOLDS = 5
MNIST_TRAIN_SUBSET_SIZE = 10_000

# %% [markdown]
# ## 1. Recreate the exact Week 1 split
#
# `load_digits` contains 1,797 examples of 8×8 grayscale images. The held-out
# test set remains untouched until all cross-validation decisions are complete.

# %%
digits = load_digits()
X, y = digits.data, digits.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"load_digits image shape: {digits.images[0].shape} (8x8)")
print(f"Training samples: {X_train.shape[0]}")
print(f"Held-out test samples: {X_test.shape[0]}")

# %% [markdown]
# ## 2. Compare four classifiers with five-fold cross-validation
#
# Every score below comes only from `X_train, y_train`. No test-set score is
# used to choose the model.

# %%
def make_model(model_name, svc_probability=False):
    """Create a fresh classical classifier with the required settings."""
    if model_name == "Logistic Regression":
        return LogisticRegression(max_iter=1000)
    if model_name == "K-Nearest Neighbors":
        return KNeighborsClassifier()
    if model_name == "SVC":
        # Probability estimates are enabled for the final SVC for Week 3.
        return SVC(probability=svc_probability)
    if model_name == "Random Forest":
        return RandomForestClassifier(random_state=42)
    raise ValueError(f"Unknown model: {model_name}")


model_names = [
    "Logistic Regression",
    "K-Nearest Neighbors",
    "SVC",
    "Random Forest",
]
cv_results = {}

for name in model_names:
    scores = cross_val_score(make_model(name), X_train, y_train, cv=5)
    cv_results[name] = scores
    print(f"\n{name}")
    print(f"  Fold accuracies: {np.array2string(scores, precision=6)}")
    print(f"  Mean CV accuracy: {scores.mean():.6f}")
    print(f"  CV standard deviation: {scores.std():.6f}")

best_model_name = max(model_names, key=lambda name: cv_results[name].mean())
print(f"\nBest unscaled model by mean CV accuracy: {best_model_name}")

# %% [markdown]
# ## 3. Save the cross-validation comparison chart

# %%
model_short_names = ["Logistic\nRegression", "K-Nearest\nNeighbors", "SVC", "Random\nForest"]
mean_scores = [cv_results[name].mean() for name in model_names]
std_scores = [cv_results[name].std() for name in model_names]

fig, ax = plt.subplots(figsize=(9, 5.5))
bars = ax.bar(
    model_short_names,
    mean_scores,
    yerr=std_scores,
    capsize=5,
    color=["#4C78A8", "#72B7B2", "#F58518", "#54A24B"],
    edgecolor="black",
    linewidth=0.6,
)
ax.set_title("Five-Fold Cross-Validation Accuracy on load_digits (Training Set Only)")
ax.set_ylabel("Mean CV accuracy")
ax.set_ylim(max(0, min(mean_scores) - 0.04), 1.01)
ax.grid(axis="y", alpha=0.25)
ax.bar_label(bars, labels=[f"{score:.4f}" for score in mean_scores], padding=5)
fig.tight_layout()
fig.savefig("04_cv_model_comparison.png", dpi=200, bbox_inches="tight")
plt.show()
plt.close(fig)

# %% [markdown]
# ## 4. Compare the winning model with and without standard scaling
#
# Both candidates use the same five-fold training-only protocol. If the scores
# tie, the simpler unscaled candidate is retained. If SVC wins, probability
# estimates are enabled for Week 3 compatibility.

# %%
unscaled_model = make_model(
    best_model_name, svc_probability=(best_model_name == "SVC")
)
scaled_model = Pipeline(
    [
        ("scaler", StandardScaler()),
        (
            "model",
            make_model(
                best_model_name, svc_probability=(best_model_name == "SVC")
            ),
        ),
    ]
)

unscaled_scores = cross_val_score(unscaled_model, X_train, y_train, cv=CV_FOLDS)
scaled_scores = cross_val_score(scaled_model, X_train, y_train, cv=CV_FOLDS)
unscaled_mean = unscaled_scores.mean()
scaled_mean = scaled_scores.mean()

print(f"{best_model_name} without scaling: {unscaled_mean:.6f}")
print(f"{best_model_name} with StandardScaler: {scaled_mean:.6f}")

if scaled_mean > unscaled_mean:
    final_model = scaled_model
    final_preprocessing = "with StandardScaler"
else:
    final_model = unscaled_model
    final_preprocessing = "without scaling"

print(f"Kept final load_digits configuration: {best_model_name} {final_preprocessing}")
if best_model_name == "SVC":
    estimator_for_check = (
        final_model.named_steps["model"]
        if isinstance(final_model, Pipeline)
        else final_model
    )
    print(f"SVC probability enabled: {estimator_for_check.probability}")

# %% [markdown]
# ## 5. Evaluate only the final model on the held-out small-digits test set
#
# Model selection is now finished. This is the single held-out evaluation of
# the chosen `load_digits` classifier; its predictions are reused for error
# analysis. `ConfusionMatrixDisplay.from_estimator` creates the required plot.

# %%
final_model.fit(X_train, y_train)
test_predictions = final_model.predict(X_test)
test_accuracy = accuracy_score(y_test, test_predictions)
print(f"Final load_digits test accuracy: {test_accuracy:.6f}")
print(f"Final load_digits test errors: {np.sum(test_predictions != y_test)} / {len(y_test)}")

fig, ax = plt.subplots(figsize=(8, 7))
ConfusionMatrixDisplay.from_estimator(
    final_model,
    X_test,
    y_test,
    labels=np.arange(10),
    cmap="Blues",
    colorbar=False,
    ax=ax,
)
ax.set_title(f"Confusion Matrix — {best_model_name} on load_digits Test Set")
fig.tight_layout()
fig.savefig("05_confusion_matrix.png", dpi=200, bbox_inches="tight")
plt.show()
plt.close(fig)

cm = confusion_matrix(y_test, test_predictions, labels=np.arange(10))
off_diagonal = cm.copy()
np.fill_diagonal(off_diagonal, 0)
most_confused_actual, most_confused_predicted = np.unravel_index(
    np.argmax(off_diagonal), off_diagonal.shape
)
most_confused_count = off_diagonal[
    most_confused_actual, most_confused_predicted
]
print(
    "Most frequent directed confusion: "
    f"actual {most_confused_actual} predicted as {most_confused_predicted} "
    f"({most_confused_count} occurrence(s))."
)

# %% [markdown]
# ## 6. Inspect up to ten misclassified 8×8 test images

# %%
misclassified_indices = np.flatnonzero(test_predictions != y_test)
total_errors = len(misclassified_indices)
images_to_show = misclassified_indices[:10]

if total_errors < 10:
    print(f"Total test errors: {total_errors} (fewer than 10; showing all errors).")
else:
    print(f"Total test errors: {total_errors}; showing the first 10 errors.")

n_columns = 5
n_rows = max(1, int(np.ceil(max(1, len(images_to_show)) / n_columns)))
fig, axes = plt.subplots(n_rows, n_columns, figsize=(12, 2.7 * n_rows))
axes = np.asarray(axes).reshape(-1)

for ax in axes:
    ax.axis("off")

if total_errors == 0:
    axes[0].text(0.5, 0.5, "No test errors", ha="center", va="center", fontsize=16)
else:
    for ax, index in zip(axes, images_to_show):
        ax.imshow(X_test[index].reshape(8, 8), cmap="gray_r", interpolation="nearest")
        ax.set_title(
            f"Pred: {test_predictions[index]} vs Actual: {y_test[index]}",
            color="red",
            fontsize=11,
        )
        ax.axis("off")

fig.suptitle("Misclassified load_digits Test Images (8×8)", fontsize=15)
fig.tight_layout()
fig.savefig("06_misclassified_digits.png", dpi=200, bbox_inches="tight")
plt.show()
plt.close(fig)

print(
    "These errors may occur because low-resolution 8x8 images lose fine strokes "
    "that distinguish similar handwritten shapes."
)
print(
    f"Class overlap and atypical writing styles can make an actual {most_confused_actual} "
    f"resemble a predicted {most_confused_predicted}, especially when the training "
    "examples do not cover that variation."
)

# %% [markdown]
# ## 7. Train the winning model type on full-size MNIST
#
# This is a separate dataset: `mnist_784` contains 28×28 images (784 pixels),
# not the 8×8 `load_digits` images above. Pixels are divided by 255.0. A clean
# 80/20 split is made first; only 10,000 shuffled training examples are used
# for fitting, and the entire held-out test split is evaluated once.

# %%
mnist = fetch_openml("mnist_784", as_frame=False)
X_mnist = mnist.data.astype(np.float32) / 255.0
y_mnist = mnist.target.astype(np.int64)

X_mnist_train, X_mnist_test, y_mnist_train, y_mnist_test = train_test_split(
    X_mnist,
    y_mnist,
    test_size=0.2,
    random_state=42,
    stratify=y_mnist,
)

# The split shuffles by default, so this is a reproducible random subset.
X_mnist_train = X_mnist_train[:MNIST_TRAIN_SUBSET_SIZE]
y_mnist_train = y_mnist_train[:MNIST_TRAIN_SUBSET_SIZE]

print(f"mnist_784 full dataset shape: {X_mnist.shape}")
print(f"mnist_784 image shape: (28, 28)")
print(f"MNIST training subset: {X_mnist_train.shape[0]} images")
print(f"MNIST held-out test set: {X_mnist_test.shape[0]} images")

# Preserve the selected model type and scaling choice for the MNIST experiment.
mnist_model = clone(final_model)
mnist_model.fit(X_mnist_train, y_mnist_train)
mnist_test_accuracy = mnist_model.score(X_mnist_test, y_mnist_test)
print(f"MNIST held-out test accuracy: {mnist_test_accuracy:.6f}")
print(f"Target >= 93% achieved: {mnist_test_accuracy >= 0.93}")

# %% [markdown]
# ## 8. Save and reload the MNIST model
#
# The saved artifact is the MNIST (28×28) model, not the small 8×8 model. Its
# size is reported so it can be checked before any later repository upload.

# %%
joblib.dump(mnist_model, "digit_model.joblib")
model_size_bytes = Path("digit_model.joblib").stat().st_size
model_size_mib = model_size_bytes / (1024**2)
print(f"Saved digit_model.joblib ({model_size_bytes:,} bytes; {model_size_mib:.2f} MiB)")
print("Check this file size before any later GitHub push; do not commit it blindly.")

loaded_model = joblib.load("digit_model.joblib")
sample_test_images = X_mnist_test[:5]
sample_predictions = loaded_model.predict(sample_test_images)
print(f"Reloaded model type: {type(loaded_model).__name__}")
print(f"Reloaded model predictions for 5 test images: {sample_predictions.tolist()}")
print(f"Actual labels for those images: {y_mnist_test[:5].tolist()}")
assert sample_predictions.shape == (5,)
assert np.array_equal(sample_predictions, mnist_model.predict(sample_test_images))
print("Reload verification: digit_model.joblib loads cleanly and predicts correctly.")

# %% [markdown]
# ## 9. Key results for the Week 2 report

# %%
print("\n=== WEEK 2 SUMMARY ===")
for name in model_names:
    scores = cv_results[name]
    print(f"{name}: mean CV={scores.mean():.6f}, std={scores.std():.6f}")
print(f"Best model: {best_model_name}")
print(f"Without scaling: {unscaled_mean:.6f}")
print(f"With StandardScaler: {scaled_mean:.6f}")
print(f"Final load_digits test accuracy: {test_accuracy:.6f}")
print(
    f"Most confused digits: actual {most_confused_actual}, "
    f"predicted {most_confused_predicted} ({most_confused_count} error(s))"
)
print(f"Total load_digits test errors: {total_errors}")
print(f"MNIST training subset size: {MNIST_TRAIN_SUBSET_SIZE}")
print(f"MNIST test accuracy: {mnist_test_accuracy:.6f}")
print(f"Saved model size: {model_size_mib:.2f} MiB")
print("Saved model reload and prediction check: PASS")
