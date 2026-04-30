import streamlit as st
import cv2
import numpy as np
import os

from sklearn.svm import SVC

# ===== Load and Train Model (same as before) =====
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

model = SVC(kernel='linear')
model.fit(data, labels)

# ===== Streamlit UI =====
st.title("🐶 Dog vs Cat Classifier")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    st.image(image, caption="Uploaded Image", width=300)
    image = cv2.resize(image, (32, 32))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image = image.flatten().reshape(1, -1)

    prediction = model.predict(image)

    if prediction[0] == 0:
        st.success("Prediction: Cat 🐱")
    else:
        st.success("Prediction: Dog 🐶")