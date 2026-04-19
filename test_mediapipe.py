import mediapipe as mp

print("MediaPipe version:", mp.__version__)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

print("MediaPipe working correctly")