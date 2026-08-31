import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load your newly trained model
model = load_model(r"C:\Users\ramal\Desktop\AI\drowsiness_model.keras")

# Define your new class labels matching your folder names
class_labels = ["Distracted", "Focused"]

camera = cv2.VideoCapture(0)

while True:
    ret, frame = camera.read()
    if not ret:
        break

    # Resize and preprocess the frame to match your model's input size (e.g., 64x64)
    resized_frame = cv2.resize(frame, (64, 64))
    normalized_frame = np.expand_dims(resized_frame, axis=0) / 255.0

    # Predict
    prediction = model.predict(normalized_frame, verbose=0)
    class_index = int(prediction[0][0] > 0.5)  # Adjust based on your model's output layer
    label = class_labels[class_index]

    # Display text on screen
    color = (0, 255, 0) if label == "Focused" else (0, 0, 255)
    cv2.putText(frame, label, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow("Driver Focus Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()