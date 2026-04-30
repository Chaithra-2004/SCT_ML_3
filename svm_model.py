import os
import cv2
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

data = []
labels = []

base_path = "train"

for category in ["cats", "dogs"]:
    folder = os.path.join(base_path, category)
    label = 0 if category == "cats" else 1

    for img in os.listdir(folder):
        img_path = os.path.join(folder, img)
        image = cv2.imread(img_path)

        if image is None:
            continue

        image = cv2.resize(image, (32, 32))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        data.append(image.flatten())
        labels.append(label)

data = np.array(data)
labels = np.array(labels)

print("Data loaded:", data.shape)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

# Train model
print("Training SVM...")
model = SVC(kernel='linear')
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
# Test with new image
test_img = cv2.imread("test.jpg")

if test_img is not None:
    from skimage.feature import hog

image = cv2.resize(image, (64, 64))
image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

features = hog(image, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), visualize=False)

data.append(features)

    pred = model.predict(test_img)

    if pred[0] == 0:
        print("Prediction: Cat 🐱")
    else:
        print("Prediction: Dog 🐶")