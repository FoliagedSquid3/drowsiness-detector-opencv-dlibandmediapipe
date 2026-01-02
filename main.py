import cv2
import dlib
import numpy as np
from scipy.spatial import distance
import pygame  # Import Pygame for the alarm sound

# Initialize Pygame mixer for sound playback
pygame.mixer.init()

# Load the dlib face detector and landmark predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor('files_needed\\shape_predictor_68_face_landmarks.dat')

# Eye aspect ratio (EAR) threshold and consecutive frame count for drowsiness detection
EAR_THRESHOLD = 0.2  # Adjust this for better detection (based on experimentation)
FRAME_COUNT = 30  # Number of frames for detecting eye closure (can be adjusted)

# Define the indices of the facial landmarks that correspond to the eyes
LEFT_EYE = [36, 37, 38, 39, 40, 41]
RIGHT_EYE = [42, 43, 44, 45, 46, 47]

# Load your alarm sound (ensure you have a valid path to a .wav or .mp3 file)
alarm_sound = pygame.mixer.Sound('files_needed\siren-alert-96052.mp3')

def eye_aspect_ratio(eye):
    # Calculate the Euclidean distances between the two sets of vertical eye landmarks
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])

    # Calculate the horizontal distance between the horizontal landmarks
    C = distance.euclidean(eye[0], eye[3])

    # Return the Eye Aspect Ratio
    ear = (A + B) / (2.0 * C)
    return ear

# Initialize the webcam
cap = cv2.VideoCapture(0)

# Initialize the frame counter and the total blink counter
frame_counter = 0
blink_counter = 0
alarm_playing = False  # To keep track if the alarm is already playing

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Convert the frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = detector(gray)
    
    for face in faces:
        # Get the landmarks for each face
        landmarks = predictor(gray, face)

        # Get the coordinates of the eyes
        left_eye = []
        right_eye = []

        for i in LEFT_EYE:
            left_eye.append((landmarks.part(i).x, landmarks.part(i).y))
        for i in RIGHT_EYE:
            right_eye.append((landmarks.part(i).x, landmarks.part(i).y))

        # Convert the eye landmarks to numpy arrays
        left_eye = np.array(left_eye)
        right_eye = np.array(right_eye)

        # Calculate the EAR for both eyes
        left_ear = eye_aspect_ratio(left_eye)
        right_ear = eye_aspect_ratio(right_eye)

        # Calculate the average EAR for both eyes
        ear = (left_ear + right_ear) / 2.0

        # Draw the face landmarks and the eyes
        for (x, y) in left_eye:
            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
        for (x, y) in right_eye:
            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

        # Check if the eyes are closed
        if ear < EAR_THRESHOLD:
            frame_counter += 1
            if frame_counter >= FRAME_COUNT:
                blink_counter += 1
                cv2.putText(frame, "DROWSY ALERT!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                # Trigger the alarm sound if it is not already playing
                if not alarm_playing:
                    alarm_sound.play(-1)  # Play the alarm in loop
                    alarm_playing = True  # Set the alarm flag to true
        else:
            frame_counter = 0
            # Stop the alarm if the alert is no longer displayed
            if alarm_playing:
                alarm_sound.stop()
                alarm_playing = False  # Reset the alarm flag

    # Display the frame
    cv2.imshow('Drowsiness Detection', frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close the window
cap.release()
cv2.destroyAllWindows()
