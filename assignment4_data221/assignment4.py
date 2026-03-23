# Assignment 4
# Introduction to Data Science

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Input


def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# -----------------------------
# Q1 to Q5
# -----------------------------
def question_1_to_5():
    print_section("Q1 to Q5: Breast Cancer Dataset")

    data = load_breast_cancer()
    X = data.data
    y = data.target

    # Q1
    print_section("Q1 — Dataset Exploration")

    print("Shape of X:", X.shape)
    print("Shape of y:", y.shape)

    unique, counts = np.unique(y, return_counts=True)

    print("Class counts:")
    for cls, count in zip(unique, counts):
        print(f"Class {cls} ({data.target_names[cls]}): {count}")

    # written answer:
    # the dataset is a bit imbalanced since there are more benign cases than malignant
    # this matters because a model could just predict the bigger class more often and still look "accurate"
    # which is not good, especially here where missing malignant cases is a big deal

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Q2
    print_section("Q2 — Decision Tree (Entropy)")

    tree_entropy = DecisionTreeClassifier(
        criterion="entropy",
        random_state=42
    )
    tree_entropy.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, tree_entropy.predict(X_train))
    test_acc = accuracy_score(y_test, tree_entropy.predict(X_test))

    print("Train Accuracy:", train_acc)
    print("Test Accuracy:", test_acc)

    # written answer:
    # entropy is basically a measure of how mixed the data is in a node
    # the tree tries to split in a way that makes the groups more "pure"
    # if train accuracy is way higher than test, then it's probably overfitting

    # Q3
    print_section("Q3 — Constrained Decision Tree")

    tree_constrained = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=3,
        random_state=42
    )
    tree_constrained.fit(X_train, y_train)

    train_acc_c = accuracy_score(y_train, tree_constrained.predict(X_train))
    test_acc_c = accuracy_score(y_test, tree_constrained.predict(X_test))

    print("Train Accuracy:", train_acc_c)
    print("Test Accuracy:", test_acc_c)

    feature_importance = pd.Series(
        tree_constrained.feature_importances_,
        index=data.feature_names
    ).sort_values(ascending=False)

    print("Top 5 features:")
    print(feature_importance.head(5))

    # written answer:
    # limiting the depth keeps the tree simpler so it doesn't just memorize the data
    # this usually helps it perform better on new data
    # feature importance just shows which features mattered the most in decisions

    # Q4
    print_section("Q4 — Neural Network")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = Sequential([
        Input(shape=(30,)),
        Dense(16, activation="relu"),
        Dense(8, activation="relu"),
        Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        X_train_scaled,
        y_train,
        epochs=50,
        batch_size=16,
        verbose=0
    )

    train_acc_nn = model.evaluate(X_train_scaled, y_train, verbose=0)[1]
    test_acc_nn = model.evaluate(X_test_scaled, y_test, verbose=0)[1]

    print("Train Accuracy:", train_acc_nn)
    print("Test Accuracy:", test_acc_nn)

    # written answer:
    # scaling is needed because neural networks train using gradients,
    # and big differences in values can mess up learning
    # an epoch just means one full pass through all the training data

    # Q5
    print_section("Q5 — Model Comparison")

    cm_tree = confusion_matrix(y_test, tree_constrained.predict(X_test))

    y_pred_nn = (model.predict(X_test_scaled) > 0.5).astype(int)
    cm_nn = confusion_matrix(y_test, y_pred_nn)

    print("Decision Tree Confusion Matrix:\n", cm_tree)
    print("Neural Network Confusion Matrix:\n", cm_nn)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    ConfusionMatrixDisplay(cm_tree, display_labels=data.target_names).plot(ax=axes[0])
    axes[0].set_title("Decision Tree")

    ConfusionMatrixDisplay(cm_nn, display_labels=data.target_names).plot(ax=axes[1])
    axes[1].set_title("Neural Network")

    plt.tight_layout()
    plt.show()

    # written answer:
    # i would go with the neural network since it usually performs a bit better
    # decision tree is easier to understand but can overfit
    # neural network handles more complex patterns but is harder to explain


# -----------------------------
# Q6 and Q7
# -----------------------------
def question_6_and_7():
    print_section("Q6 and Q7: Fashion MNIST")

    class_names = [
        "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
        "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
    ]

    # Q6
    print_section("Q6 — CNN")

    (X_train, y_train), (X_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

    X_train = X_train / 255.0
    X_test = X_test / 255.0

    X_train = X_train.reshape(-1, 28, 28, 1)
    X_test = X_test.reshape(-1, 28, 28, 1)

    model = Sequential([
        Input(shape=(28, 28, 1)),
        Conv2D(32, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(64, activation="relu"),
        Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(X_train, y_train, epochs=15, batch_size=64)

    test_acc = model.evaluate(X_test, y_test)[1]
    print("Test Accuracy:", test_acc)

    # written answer:
    # CNNs work better for images because they look at local patterns instead of flattening everything
    # the conv layer is learning things like edges and simple shapes

    # Q7
    print_section("Q7 — Error Analysis")

    y_pred = np.argmax(model.predict(X_test), axis=1)

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:\n", cm)

    ConfusionMatrixDisplay(cm, display_labels=class_names).plot()
    plt.show()

    misclassified = np.where(y_pred != y_test)[0]

    for i in misclassified[:3]:
        plt.imshow(X_test[i].reshape(28, 28), cmap="gray")
        plt.title(f"True: {class_names[y_test[i]]}, Pred: {class_names[y_pred[i]]}")
        plt.axis("off")
        plt.show()

    # written answer:
    # the model mixes up similar looking clothes like shirts and pullovers
    # one way to improve this is using a deeper model or adding more training data


def main():
    question_1_to_5()
    question_6_and_7()


if __name__ == "__main__":
    main()