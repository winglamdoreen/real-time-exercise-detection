# detection_5.py - Enhanced Real-Time Exercise Classification Logic

# Import necessary libraries and modules
import cv2
import numpy as np
from keras.models import load_model

# Load pre-trained machine learning model
model = load_model('exercise_classification_model.h5')

# Define a function for real-time exercise recognition
def classify_exercise(frame):
    """
    Classifies the exercise being performed given a video frame.

    Parameters:
        frame (numpy.ndarray): The video frame for exercise classification.

    Returns:
        str: Label of the predicted exercise.
    """
    # Pre-process the frame
    resized_frame = cv2.resize(frame, (224, 224))
    normalized_frame = resized_frame / 255.0
    input_data = np.expand_dims(normalized_frame, axis=0)

    # Predict using the loaded model
    predictions = model.predict(input_data)
    exercise_label = np.argmax(predictions)
    return exercise_label

# Set up video capture for real-time processing
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture video frame. Exiting.")
        break

    # Get classification for the current frame
    exercise = classify_exercise(frame)
    print(f"Detected exercise: {exercise}")

    # Display the video with classification results
    cv2.putText(frame, f"Exercise: {exercise}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow('Exercise Classification', frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources and close windows
cap.release()
cv2.destroyAllWindows()