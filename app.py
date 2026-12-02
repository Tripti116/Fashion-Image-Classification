


import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Fashion Image Classifier",
    page_icon="👗",
    layout="centered"
)

# Clothing categories
class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]


# Load trained CNN model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "models/fashion_cnn_model.keras"
    )


# Load Fashion-MNIST test images
@st.cache_data
def load_sample_images():
    (_, _), (images, labels) = (
        tf.keras.datasets.fashion_mnist.load_data()
    )
    return images, labels


model = load_model()
sample_images, sample_labels = load_sample_images()


# Application heading
st.title("👗 Fashion Image Classifier")

st.write(
    "Classify clothing images using a "
    "Convolutional Neural Network."
)

st.info(
    "For reliable predictions, use Fashion-MNIST "
    "sample images. External photographs may produce "
    "unreliable results."
)

st.divider()


# Select image source
st.subheader("Choose an Image")

image_source = st.radio(
    "Select image source:",
    ["Try Sample Images", "Upload Your Own Image"],
    horizontal=True
)


selected_image = None
actual_label = None


# Option 1: Fashion-MNIST sample images
if image_source == "Try Sample Images":

    st.write("Choose a clothing category:")

    selected_category = st.selectbox(
        "Clothing Category",
        class_names
    )

    category_index = class_names.index(selected_category)

    # Find test images belonging to selected category
    matching_indices = np.where(
        sample_labels == category_index
    )[0]

    selected_index = st.selectbox(
        "Select Sample Image",
        matching_indices[:20].tolist()
    )

    selected_image = sample_images[selected_index]
    actual_label = sample_labels[selected_index]

    st.image(
        selected_image,
        caption=f"Actual Category: {class_names[actual_label]}",
        width=200,
        clamp=True
    )


# Option 2: Upload an external image
else:

    uploaded_file = st.file_uploader(
        "Upload a fashion image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        selected_image = Image.open(uploaded_file)

        st.image(
            selected_image,
            caption="Uploaded Image",
            width=300
        )


st.divider()


# Classification
if selected_image is not None:

    if st.button(
        "🔍 Classify Image",
        use_container_width=True
    ):

        with st.spinner("Classifying image..."):

            # Prepare Fashion-MNIST sample
            if image_source == "Try Sample Images":

                image_array = selected_image.astype(
                    "float32"
                ) / 255.0

            # Prepare external uploaded image
            else:

                processed_image = selected_image.convert("L")

                processed_image = processed_image.resize(
                    (28, 28),
                    Image.Resampling.LANCZOS
                )

                image_array = np.array(
                    processed_image
                ).astype("float32") / 255.0

            # Add batch and channel dimensions
            image_array = np.expand_dims(
                image_array,
                axis=(0, -1)
            )

            # Generate prediction
            predictions = model.predict(
                image_array,
                verbose=0
            )

            predicted_class = np.argmax(
                predictions[0]
            )

            confidence = (
                predictions[0][predicted_class] * 100
            )

        # Display prediction
        st.success("Classification completed!")

        st.subheader("Prediction Result")

        st.markdown(
            f"### {class_names[predicted_class]}"
        )

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

        # Show actual and predicted categories
        if image_source == "Try Sample Images":

            st.write(
                f"**Actual Category:** "
                f"{class_names[actual_label]}"
            )

            if predicted_class == actual_label:
                st.success("Correct Prediction!")
            else:
                st.warning("Incorrect Prediction.")

        else:

            st.warning(
                "External photographs may not follow "
                "the Fashion-MNIST image distribution. "
                "Predictions may be unreliable."
            )

        st.divider()

        # Display class-wise probabilities
        st.subheader("Class-wise Prediction Probabilities")

        probability_df = pd.DataFrame({
            "Clothing Category": class_names,
            "Probability": predictions[0] * 100
        })

        probability_df = probability_df.sort_values(
            by="Probability",
            ascending=False
        )

        st.bar_chart(
            probability_df.set_index("Clothing Category")
        )

        st.dataframe(
            probability_df.reset_index(drop=True).style.format(
                {"Probability": "{:.2f}%"}
            ),
            use_container_width=True,
            hide_index=True
        )


# Footer
st.divider()

st.caption(
    "Fashion Image Classification | "
    "Powered by Convolutional Neural Networks"
)
