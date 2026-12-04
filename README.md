# Road Damage Detection Using YOLOv8

## Project Overview

Road Damage Detection is a deep learning-based project that uses YOLOv8 (You Only Look Once) to automatically detect and localize road damage from images.

The system identifies three types of road damage:

- **Potholes**
- **Cracks**
- **Manholes**

A simple Streamlit web interface allows users to upload road images and view the detection results.

## Objective

To develop a deep learning-based road damage detection system using YOLOv8 that identifies and localizes potholes, cracks, and manholes from road images.

## Technologies Used

- Python
- YOLOv8
- Ultralytics
- Streamlit
- OpenCV
- Google Colab

## Dataset

**Dataset Name:** Road Damage Dataset – Potholes, Cracks and Manholes

**Source:** Kaggle

https://www.kaggle.com/datasets/lorenzoarcioni/road-damage-dataset-potholes-cracks-and-manholes

## Model Details

- Model: YOLOv8n
- Training Platform: Google Colab
- Image Size: 640 × 640
- Training Epochs: 30
- Classes: 3

## Application Features

- Upload road images.
- Detect potholes, cracks, and manholes.
- Display detected objects with bounding boxes.
- Show prediction confidence scores.
- View the processed detection image.

## Project Structure

```text
Road-Damage-Detection-YOLOv8/
│
├── app.py
├── best.pt
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/USERNAME/Road-Damage-Detection-YOLOv8.git
```

**2. Navigate to the project folder**

```bash
cd Road-Damage-Detection-YOLOv8
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```

## Expected Output

The application displays the uploaded road image along with detected road damage, bounding boxes, class names, and confidence scores.

## Author

Gayathri Venugopal
