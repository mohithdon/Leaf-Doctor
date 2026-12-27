# 🌿 Leaf Doctor – AI-Powered Plant Disease Detection

🌐 **Live Demo:** [Open Leaf Doctor](https://leaf-doctor-25s25tqq686bvsuqt6d9b3.streamlit.app/)
## 🖥️ Application Preview

![Leaf Doctor Dashboard](SCREENSHOTS/DASHBOARD%20LEAFDOCTOR.png)

Leaf Doctor is a deep learning-based web application that identifies plant diseases from leaf images using **MobileNetV2 Transfer Learning** and **Streamlit**.

The application helps users analyze plant leaf images, view predicted diseases, explore confidence scores, and visualize the regions influencing model predictions.

## 🚀 Features

- **AI Disease Detection:** Predicts plant diseases from uploaded leaf images.
- **Top 3 Predictions:** Displays the three most likely disease classes with confidence scores.
- **Grad-CAM Visualization:** Highlights image regions influencing the model's prediction.
- **Camera Input:** Capture or upload leaf images for analysis.
- **Batch Prediction:** Analyze multiple leaf images together.
- **Prediction History:** View previous predictions during the session.
- **Model Performance:** Explore training history, classification report, and confusion matrix.
- **CSV Export:** Download batch prediction results.

## 🧠 Technology Stack

- Python
- TensorFlow / Keras
- MobileNetV2
- Streamlit
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- Pillow

## 📊 Dataset

The model was trained using the **PlantVillage dataset**, containing 38 plant disease and healthy-leaf classes.

The dataset contains approximately 54,305 images.

**Note:** PlantVillage images were collected under controlled conditions. Real-world performance may be lower because of differences in lighting, backgrounds, camera quality, and leaf conditions.

## 📈 Model Performance

The trained model achieved approximately **96% test accuracy** on the held-out PlantVillage test dataset.

This result represents performance on the test dataset, not a guarantee of accuracy on real-world plant photographs.

## 💻 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/mohithdon/Leaf-Doctor.git
```

### 2. Open the project folder

```bash
cd Leaf-Doctor
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

## 📁 Project Structure

```text
Leaf-Doctor/
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── leaf_model.keras
├── classes.json
├── report.txt
├── history.png
└── confusion_matrix.png
```

## ⚠️ Disclaimer

Leaf Doctor is an educational AI/ML project. Its predictions are not professional agricultural diagnoses. Always verify disease symptoms with a qualified agricultural expert before making treatment decisions.

## 👨‍💻 Author

**Mohith Jhajhrya**

GitHub: [@mohithdon](https://github.com/mohithdon)
