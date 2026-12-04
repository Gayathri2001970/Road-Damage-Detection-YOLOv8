
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Road Damage Detection",
    page_icon="🚧",
    layout="wide"
)

# Application title
st.title("🚧 Road Damage Detection")
st.write("AI-Based Road Damage Detection Using YOLOv8")

# Load trained YOLO model
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "best.pt"
    return YOLO(str(model_path))

model = load_model()

# Upload road image
uploaded_file = st.file_uploader(
    "Upload a road image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")
    st.image(image, use_container_width=True)

    # Detection button
    if st.button("Detect Road Damage"):

        with st.spinner("Detecting road damage..."):

            results = model.predict(image, conf=0.25)

            # Generate detection image
            result_image = results[0].plot()[:, :, ::-1]

            st.subheader("Detection Results")
            st.image(result_image, use_container_width=True)

            # Display detected objects
            st.subheader("Detected Objects")

            boxes = results[0].boxes

            if len(boxes) > 0:

                for box in boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    class_name = model.names[class_id]

                    st.write(
                        f"**{class_name}** — "
                        f"Confidence: {confidence:.2%}"
                    )

            else:
                st.info("No road damage detected.")
