import cv2 as cv
import mediapipe as mp
from pynput.keyboard import Key, Controller
import time

keyboard = Controller()

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

video = cv.VideoCapture(0)

last_action = ""
delay = 0.30
last_time = time.time()

wrist_ref_y = None
JUMP_THRESHOLD = 40

def count_fingers(hand_landmarks, w, h):
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]

    count = 0
    for tip, pip in zip(tips, pips):
        tip_y = hand_landmarks.landmark[tip].y
        pip_y = hand_landmarks.landmark[pip].y
        if tip_y < pip_y:
            count += 1

    return count

while True:
    success, image = video.read()
    if not success:
        continue

    image = cv.flip(image, 1)
    h, w, c = image.shape

    rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        hand = results.multi_hand_landmarks[0]

        mp_drawing.draw_landmarks(
            image, hand, mp_hands.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(255,255,255), thickness=2),
            mp_drawing.DrawingSpec(color=(0,0,255), thickness=3, circle_radius=3)
        )

        wrist = hand.landmark[0]
        wrist_y = int(wrist.y * h)

        if wrist_ref_y is None:
            wrist_ref_y = wrist_y

        fingers = count_fingers(hand, w, h)

        if time.time() - last_time > delay:
            action = "NONE"

            if fingers >= 4:
                action = "ACCELERATE"
                keyboard.press(Key.right)
                keyboard.release(Key.left)

            elif fingers == 0:
                action = "BRAKE"
                keyboard.press(Key.left)
                keyboard.release(Key.right)

            elif wrist_y < wrist_ref_y - JUMP_THRESHOLD:
                action = "BRAKE"
                keyboard.press(Key.left)
                keyboard.release(Key.right)

            else:
                keyboard.release(Key.left)
                keyboard.release(Key.right)

            if action != last_action:
                print(action)
                last_action = action

            last_time = time.time()

    cv.imshow("Hill Climb - Hand Gesture Control", image)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv.destroyAllWindows()
