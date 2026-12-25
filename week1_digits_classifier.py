"""Week 1: Your First Image Classifier with scikit-learn."""

import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


def main():
    # Load the 8x8 digits dataset and inspect its images and labels.
    digits = load_digits()
    print("digits.images.shape:", digits.images.shape)
    print("digits.target[:10]:", digits.target[:10])

    # Display the first 10 images with their actual labels.
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for ax, image, label in zip(
        axes.ravel(), digits.images[:10], digits.target[:10]
    ):
        ax.imshow(image, cmap="gray")
        ax.set_title(f"Label: {label}")
        ax.axis("off")
    fig.suptitle("First 10 images from load_digits")
    fig.tight_layout()
    plt.show()

    # Each 8x8 image is already flattened to 64 features in digits.data.
    X = digits.data
    y = digits.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print("\nX_train.shape:", X_train.shape)
    print("X_test.shape:", X_test.shape)
    print("y_train.shape:", y_train.shape)
    print("y_test.shape:", y_test.shape)

    # Fit an initial KNN classifier on the training data only.
    initial_model = KNeighborsClassifier(n_neighbors=3)
    initial_model.fit(X_train, y_train)
    initial_accuracy = initial_model.score(X_test, y_test)
    print(f"\nInitial KNN (n_neighbors=3) test accuracy: {initial_accuracy:.6f}")

    # Compare all requested neighbor counts using the same train/test split.
    neighbor_values = [1, 3, 5, 9]
    results = []
    for n_neighbors in neighbor_values:
        model = KNeighborsClassifier(n_neighbors=n_neighbors)
        model.fit(X_train, y_train)
        accuracy = model.score(X_test, y_test)
        results.append((n_neighbors, accuracy))

    print("\nKNN neighbor comparison")
    print("n_neighbors | test_accuracy")
    print("------------+--------------")
    for n_neighbors, accuracy in results:
        print(f"{n_neighbors:>11} | {accuracy:.6f}")

    best_accuracy = max(accuracy for _, accuracy in results)
    best_neighbors = [
        n_neighbors for n_neighbors, accuracy in results if accuracy == best_accuracy
    ]
    print(f"\nBest test accuracy: {best_accuracy:.6f}")
    print("Best n_neighbors:", best_neighbors)

    # If multiple values tie, use the smallest one for this visualization.
    visualization_neighbors = min(best_neighbors)
    visualization_model = KNeighborsClassifier(
        n_neighbors=visualization_neighbors
    )
    visualization_model.fit(X_train, y_train)
    predictions = visualization_model.predict(X_test[:10])

    # Show the first 10 test images; incorrect prediction titles are red.
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    test_images = X_test[:10].reshape(-1, 8, 8)
    for ax, image, prediction, actual in zip(
        axes.ravel(), test_images, predictions, y_test[:10]
    ):
        ax.imshow(image, cmap="gray")
        title_color = "red" if prediction != actual else "black"
        ax.set_title(
            f"pred: {prediction} | actual: {actual}", color=title_color
        )
        ax.axis("off")
    fig.suptitle(
        f"First 10 test images — KNN (n_neighbors={visualization_neighbors})"
    )
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
