# Image Classification Model

A CNN-based image classifier built with TensorFlow/Keras and OpenCV. Give it a photo and it predicts what the image shows.

**Recognised classes:** Plane, Car, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck

## Tech Stack
Python | TensorFlow/Keras | OpenCV | NumPy | Matplotlib

## Model Architecture
| Layer | Purpose |
|---|---|
| 3 x Conv2D (32, 64, 64 filters) | Detect edges, shapes and textures |
| 2 x MaxPooling2D | Reduce size, keep key features |
| Flatten + Dense(64) | Combine features |
| Dense(10, softmax) | Probability for each class |

Optimizer: Adam | Loss: sparse categorical cross-entropy | Test accuracy: **XX%**

## Quick Start
```bash
git clone https://github.com/Supratim348/image-classification-model.git
cd image-classification-model
pip install tensorflow opencv-python numpy matplotlib
python main.py
```
Put your image at `images/bird.jpg` (or change the path in `main.py`).

Example output:
```
Prediction is Bird
```

## Project Structure
```
|-- main.py                  # loads the model and predicts
|-- image_classifier.keras   # trained model
|-- images/                  # input images
`-- README.md
```

## Notes
- The model expects **32x32** images. Resize larger photos with `img = cv.resize(img, (32, 32))`.
- It can only predict the 10 classes above; anything else is forced into the closest one.

## Future Improvements
- Auto-resize input images
- Data augmentation and dropout for better accuracy
- Web UI with Streamlit/Flask for uploading images
- Transfer learning (e.g. MobileNetV2)