# COVID-19 X-Ray Image Classification with TensorFlow

## Overview

This project is an **entry-level image classification model** built using TensorFlow and Keras. The goal is to classify X-ray images into **three classes**:

- Covid
- Normal
- Viral Pneumonia

This project is intended for **learning and practice** with convolutional neural networks (CNNs) and image preprocessing.

---

## Dataset

The dataset is organized as follows:

Covid19-dataset/
├── train/
│ ├── Covid/
│ ├── Normal/
│ └── Viral Pneumonia/
└── test/
├── Covid/
├── Normal/
└── Viral Pneumonia/


- Images are **grayscale X-rays**
- Multi-class classification problem (3 classes)
- Images are preprocessed to **128×128 pixels** for the model

---

## Preprocessing

1. Images are loaded using `ImageDataGenerator` from `tensorflow.keras.preprocessing.image`.
2. Pixel values are **rescaled to 0–1** for better neural network training.
3. Training and validation data are separated using `flow_from_directory()` with `class_mode='sparse'`.

---

## Model Architecture

The CNN model consists of:

1. **Convolutional layers** with `Conv2D` → extract spatial features
2. **MaxPooling layers** → reduce feature map size and parameters
3. **Flatten layer** → convert 2D features into 1D
4. **Dense hidden layer** → learn combinations of features
5. **Dropout layer** → prevent overfitting
6. **Output Dense layer with softmax** → 3-class predictions

Example architecture:

Conv2D → MaxPooling2D → Conv2D → MaxPooling2D → Flatten → Dense(16) → Dropout(0.3) → Dense(3)


---

## Training

- Loss function: `SparseCategoricalCrossentropy`
- Optimizer: `Adam` with learning rate 0.001
- Metrics: `accuracy`
- Batch size: 32
- Epochs: 20 (can be adjusted)

---

## Using the Model for Predictions

To classify a new X-ray image:

1. Preprocess the image:
   - Resize to 128×128
   - Convert to grayscale
   - Rescale pixel values to 0–1
2. Add batch dimension: `(1, 128, 128, 1)`
3. Predict with the model:

```python
predictions = model.predict(img_array)
predicted_class = np.argmax(predictions)

4. Map to class names:

class_names = ['Covid', 'Normal', 'Viral Pneumonia']
print(class_names[predicted_class])

