# Fashion Image Classification Using CNN

**Project ID:** DL-09\
**Domain:** Retail\
**Model:** Convolutional Neural Network (CNN)

## 1. Project Overview

This project develops a CNN-based image classifier that categorises
Fashion-MNIST images into 10 predefined apparel classes. The trained
model is integrated into a Streamlit application that supports
sample-image selection and image upload.

## 2. Problem Statement

Manually categorising apparel images can be time-consuming in retail
catalogue workflows. This project explores automated classification of
clothing images using a convolutional neural network.

## 3. Objectives

-   Load and explore the Fashion-MNIST dataset.
-   Preprocess grayscale images for CNN input.
-   Build, train and validate a CNN classifier.
-   Evaluate performance on the official test set.
-   Analyse errors using a classification report and confusion matrix.
-   Demonstrate inference through a Streamlit application.

## 4. Dataset

The project uses **Fashion-MNIST**, provided by Zalando Research.

-   Dataset source: https://github.com/zalandoresearch/fashion-mnist
-   70,000 grayscale images in total.
-   60,000 original training images and 10,000 official test images.
-   Image dimensions: 28 × 28 pixels.
-   Number of classes: 10.

The original 60,000-image training partition was split into 54,000
training images and 6,000 validation images using a stratified 90:10
split (`random_state=42`). The official 10,000-image test partition was
kept separate for final evaluation.

### Classes

T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker,
Bag, Ankle boot.

## 5. Technology Stack

  Technology             Use
  ---------------------- ------------------------------------------
  Python                 Main programming language
  TensorFlow / Keras     CNN construction, training and inference
  NumPy                  Array operations and preprocessing
  Pandas                 Tabular results
  Matplotlib / Seaborn   Visualisation
  Scikit-learn           Data splitting and evaluation metrics
  Streamlit              Interactive inference interface
  Pillow                 Image handling
  Jupyter Notebook       Experimentation and documentation

## 6. Methodology

1.  Load Fashion-MNIST using `tf.keras.datasets.fashion_mnist`.
2.  Inspect sample images, class distribution and pixel values.
3.  Convert pixel values to `float32` and normalise from `[0, 255]` to
    `[0, 1]`.
4.  Add a channel dimension, producing image tensors of shape
    `(28, 28, 1)`.
5.  Split the original training data into training and validation
    partitions (90:10, stratified).
6.  Build and compile a Sequential CNN.
7.  Train for 10 epochs with batch size 64.
8.  Evaluate on the untouched official test partition.
9.  Generate a classification report, confusion matrix and sample
    predictions.
10. Save the model and use it in Streamlit.

## 7. CNN Architecture

  Layer          Configuration
  -------------- -------------------------
  Input          28 × 28 × 1
  Conv2D         32 filters, 3 × 3, ReLU
  MaxPooling2D   2 × 2
  Conv2D         64 filters, 3 × 3, ReLU
  MaxPooling2D   2 × 2
  Flatten        Feature vector
  Dense          128 units, ReLU
  Dropout        0.30
  Output Dense   10 units, Softmax

The notebook reports **225,034 total parameters**.

### Training configuration

-   Optimizer: Adam
-   Loss: Sparse categorical crossentropy
-   Metric: Accuracy
-   Epochs: 10
-   Batch size: 64
-   Validation set: 6,000 images

## 8. Results

The following values are taken from the latest saved outputs in the
submitted notebook.

  Metric                                 Result
  -------------------------------- ------------
  Training accuracy (epoch 10)           93.28%
  Validation accuracy (epoch 10)         92.37%
  Test accuracy                      **90.98%**
  Test loss                              0.2508

### Per-class test metrics

  Class           Precision   Recall   F1-score
  ------------- ----------- -------- ----------
  T-shirt/top          0.86     0.86       0.86
  Trouser              0.99     0.98       0.99
  Pullover             0.84     0.87       0.86
  Dress                0.91     0.91       0.91
  Coat                 0.88     0.81       0.85
  Sandal               0.99     0.98       0.99
  Shirt                0.73     0.76       0.74
  Sneaker              0.96     0.96       0.96
  Bag                  0.98     0.98       0.98
  Ankle boot           0.96     0.97       0.97

The model's strongest F1-scores are for Trouser and Sandal (0.99). Shirt
has the lowest F1-score (0.74), indicating that this class is
comparatively challenging.

## 9. Streamlit Application

The Streamlit interface provides two image sources:

-   **Try Sample Images:** Select a category and a sample from the
    Fashion-MNIST test partition. The app displays the actual label
    alongside the prediction.
-   **Upload Your Own Image:** Upload a JPG, JPEG or PNG image for an
    experimental prediction.

The interface displays the predicted category, softmax confidence and
class-wise probability distribution.

**Important limitation:** The model was trained on small, centred, 28 ×
28 grayscale Fashion-MNIST images. Arbitrary real-world product
photographs may differ in background, scale, pose, lighting and visual
appearance. Therefore, external-photo predictions are experimental and
are not guaranteed to be reliable. A high softmax confidence is not
proof that a prediction is correct.

## 10. Installation and Execution

### Prerequisites

Python and pip. The development environment used Python 3.14.6;
dependency compatibility may vary by platform.

### Setup

``` bash
git clone <your-repository-url>
cd Fashion-Image-Classification

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

On macOS/Linux, activate the environment with:

``` bash
source .venv/bin/activate
```

Run the application from the project root:

``` bash
streamlit run app.py
```

Ensure that `models/fashion_cnn_model.keras` exists before launching the
app.

## 11. Project Structure

``` text
Fashion-Image-Classification/
├── dataset/
├── models/
│   └── fashion_cnn_model.keras
├── notebooks/
│   └── fashion_classification.ipynb
├── screenshots/
├── app.py
├── requirements.txt
└── README.md
```

## 12. Limitations and Future Work

### Limitations

-   The model is trained only on the 10 Fashion-MNIST categories.
-   The input resolution is low (28 × 28 grayscale).
-   Real-world product images may not match the training distribution.
-   The classifier predicts one category per image and is not an object
    detector.

### Future improvements

-   Experiment with data augmentation that preserves the Fashion-MNIST
    task.
-   Explore regularisation and architecture variations.
-   Evaluate robustness on controlled, Fashion-MNIST-like
    transformations.
-   Improve the interface and add clearer input guidance.
-   Investigate calibration and confidence-threshold strategies.

## 13. References

1.  Zalando Research, Fashion-MNIST:
    https://github.com/zalandoresearch/fashion-mnist
2.  TensorFlow documentation: https://www.tensorflow.org/
3.  Keras documentation: https://keras.io/
4.  Streamlit documentation: https://docs.streamlit.io/
5.  Scikit-learn documentation: https://scikit-learn.org/stable/

## 14. Acknowledgements

This project was prepared for the Bleep Education internship assignment
DL-09 --- Fashion Image Classification. The Fashion-MNIST dataset is
provided by Zalando Research. Open-source Python libraries and their
documentation were used in development.

------------------------------------------------------------------------

**Project:** Fashion Image Classification Using CNN\
**Project ID:** DL-09\
**Domain:** Retail
