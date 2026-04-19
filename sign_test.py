import cv2
import mediapipe as mp
import numpy as np
import keras
from keras.models import load_model
import pickle
import pyttsx3
import threading

# Load trained model
model = load_model("sign_language_landmark_model.h5", compile=False)

# Load label encoder
with open("label_encoder.pkl", "rb") as f:
    encoder = pickle.load(f)

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7
)

# ---------- Speech Function ----------
def speak_text(text):
    engine = pyttsx3.init()            # new engine every time
    rate = engine.getProperty('rate')
    engine.setProperty('rate', rate - 80)   # slower speech
    engine.say(text)
    engine.runAndWait()
    engine.stop()
    del engine                           # completely destroy engine


word = ""
previous_letter = ""
frame_count = 0

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            features = []

            for lm in hand_landmarks.landmark:
                features.append(lm.x)
                features.append(lm.y)
                features.append(lm.z)

            features = np.array(features).reshape(1, -1)

            prediction = model.predict(features, verbose=0)

            confidence = np.max(prediction)

            if confidence > 0.80:

                class_id = np.argmax(prediction)
                letter = encoder.inverse_transform([class_id])[0]

                if letter == previous_letter:
                    frame_count += 1
                else:
                    frame_count = 0

                if frame_count > 8:

                    if letter == "space":
                        word += " "

                    elif letter == "delete":
                        word = word[:-1]

                    elif letter != "nothing":
                        word += letter

                    frame_count = 0

                previous_letter = letter

                cv2.putText(frame, letter, (50,50),
                            cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

    # Display word
    cv2.putText(frame, word, (50,100),
                cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,0),2)

    cv2.imshow("Sign Language Recognition", frame)

    key = cv2.waitKey(1)

    # Press S to speak full word
    if key == ord('s'):

        if word.strip() != "":

            speak_word = word.strip()

            print("Speaking:", speak_word)

            # Run speech in separate thread
            threading.Thread(target=speak_text, args=(speak_word,), daemon=True).start()

            word = ""   # reset buffer after speaking

    # ESC to exit
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()