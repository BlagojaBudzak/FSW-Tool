<div align="center">

# FSW Measurement Tool

### AI-Assisted Friction Stir Weld Inspection

Industrial desktop application for automated weld measurement using Computer Vision and Deep Learning.

---

### Developed by

# Blagoja Budzakoski

### Chemistry × Machine Learning

#### Budzak AI Labs

</div>

---

> **Transform microscope images into engineering measurements in seconds.**
>
> FSW Measurement Tool automates one of the most repetitive tasks in Friction Stir Weld quality control by detecting weld geometry, calculating critical measurements, evaluating specification limits, and generating production-ready Excel reports.

---

# 🖥️ Architecture Preview

![image](assets/archi.png)

---

# ✨ Features

- 🤖 AI-powered weld geometry detection
- 📦 Batch processing of ZIP archives
- 📏 Automatic penetration & misalignment measurements
- 📊 Engineering specification evaluation (PASS / FAIL)
- 🖼️ Annotated image generation
- 📄 Automatic Excel report generation
- 🖥️ Modern PyQt6 desktop interface
- ⚡ Multi-threaded processing (responsive UI)

---

# 🎬 Demo

![demo](assets/process.gif)

---

# 📖 Why I Built This

**Inspecting Friction Stir Weld (FSW)** cross-sections typically requires engineers to measure each weld manually using microscopy software.

The workflow is repetitive:

1. Draw measurements – Manually place measurement lines on the weld image.
2. Record results – Transfer measurements into an Excel spreadsheet or quality report.
3. Repeat – Perform the same process for every weld specimen.

This approach is:

* Time-consuming
* Repetitive
* Dependent on operator consistency
* Prone to manual transcription errors

I wanted to investigate whether modern Computer Vision and Deep Learning could automate this workflow while integrating seamlessly into existing industrial quality-control procedures.

The result is FSW Measurement Tool—an AI-assisted desktop application that analyzes microscope images and generates engineering measurements in seconds.

> **Example:** For a batch of 30 weld specimens, the tool can reduce measurement time from several hours to just a few minutes, with the engineer verifying the results rather than performing every measurement manually.

---

# 📸 Screenshots

## Main Window

![image](assets/gui_main.png)

```
assets/gui_main.png
```

---

## Prediction Review

![image](assets/review_window.png)

```
assets/review_window.png
```

---

## AI Detection

![image](assets/prediction.png)

```
assets/prediction.png
```

---

## Excel Report

![image](assets/excel_output.png)

```
assets/excel_output.png
```

---

# 🧠 Behind the Scenes

Unlike traditional image processing approaches, this application uses a deep neural network to detect weld geometry directly from microscope images.

The detected keypoints are converted into engineering measurements through a custom geometry engine before being evaluated against predefined quality specifications.

Pipeline:

```
Input Image

↓

Neural Network

↓

6 Keypoints

↓

Geometry Engine

↓

Measurements

↓

PASS / FAIL

↓

Excel Report
```

---

# 🏗 AI Model

Model:

- ResNet-50 Backbone
- Heatmap Regression
- PyTorch Lightning
- OpenCV
- Albumentations

Training:

- 149 manually labeled weld cross-sections
- Images annotated by the author
- Data augmentation
- Transfer learning
- Heatmap-based keypoint localization

The model predicts six keypoints defining weld penetration and interface geometry before calculating engineering measurements.

---

# 📈 Performance

| Metric | Value |
|----------|---------|
| Best Validation Loss | 0.0037 |
| Validation PCK @ 5 px | 84.8 % |
| Test PCK @ 5 px | 66.7 % |
| Training Epochs | 150 |

> The test dataset consists of weld samples never seen during training.

---

# 🏭 Adaptable to New Manufacturing Lines

Every manufacturer has unique:

- weld geometry
- microscope configuration
- acceptance criteria
- annotation procedures

FSW Measurement Tool is designed to be retrained on customer-specific datasets, allowing the AI model to adapt to new production environments while preserving the existing desktop workflow.

This makes the software suitable as a customizable industrial inspection platform rather than a single-purpose application.

---

# 📂 Repository Structure

```text
FSW-Tool/
│
├── app/
│   ├── gui.py
│   ├── inference.py
│   ├── pipeline.py
│   └── report.py
│
├── training/
│   ├── dataset.py
│   ├── extract.py
│   ├── model.py
│   ├── train.py
│   └── verify.py
│
├── configs/
│
├── assets/
│
├── docs/
│
├── models/
│
├── LICENSE
├── README.md
└── requirements.txt
```

---

# ⚙ Tech Stack

| Category | Technology |
|------------|----------------|
| Language | Python |
| Deep Learning | PyTorch |
| Training | PyTorch Lightning |
| Computer Vision | OpenCV |
| Image Augmentation | Albumentations |
| GUI | PyQt6 |
| Excel Export | OpenPyXL |
| Packaging | PyInstaller |

---

# 🚀 Future Improvements

- Manual keypoint correction
- Active Learning
- Confidence estimation
- Automatic retraining
- Support for additional microscope configurations
- Multi-model management
- Customer-specific project profiles

---

# 🔒 Model Availability

The trained model weights are **not included** in this repository.

The training dataset is proprietary and is therefore **not distributed**.

This repository focuses on demonstrating the software architecture, application workflow, and machine learning approach.

---

# 💼 Commercial Use

FSW Measurement Tool was developed as both a portfolio project and a proof-of-concept for industrial AI-assisted quality control.

The software architecture allows adaptation to customer-specific weld geometries, annotation standards, and production requirements through retraining on proprietary datasets.

For collaboration, customization, or commercial inquiries, feel free to get in touch.

---

# 👨‍🔬 About the Author

## Blagoja Budzakoski

**Chemistry × Machine Learning**

Founder of **Budzak AI Labs**

I enjoy building machine learning applications that solve real engineering and scientific problems, with interests spanning:

- Industrial Computer Vision
- Deep Learning
- Graph Neural Networks
- Computational Chemistry
- Scientific Machine Learning
- AI for Manufacturing

---

# 📜 License

This project is released under the MIT License.

See the LICENSE file for details.