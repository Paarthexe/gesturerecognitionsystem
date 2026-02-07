import cv2
import mediapipe as mp
import math
import time
import numpy as np

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

GestureMode = False
speed_mode = False
trace_mode = False
trace_points = []

palm_hold_start = None
HOLD_TIME = 2.0
last_cmd_time = 0
CMD_COOLDOWN = 1.5

message_text = ""
message_until = 0
MESSAGE_TIME = 1.2

def show_message(text):
    global message_text, message_until
    message_text = text
    message_until = time.time() + MESSAGE_TIME

def save_trace_image(trace_points, frame_shape):
    if len(trace_points) < 2:
        return
    h, w, _ = frame_shape
    canvas = np.ones((h, w, 3), dtype=np.uint8) * 255
    for i in range(1, len(trace_points)):
        cv2.line(canvas, trace_points[i-1], trace_points[i], (0,0,0), 4)
    filename = f"trace_{int(time.time())}.png"
    cv2.imwrite(filename, canvas)
    show_message("Trace Saved")

def detect_fingers(hand):
    fingers = []
    fingers.append(hand.landmark[4].x < hand.landmark[3].x)

    tips = [8,12,16,20]
    pips = [6,10,14,18]
    for t,p in zip(tips,pips):
        fingers.append(hand.landmark[t].y < hand.landmark[p].y)
    return fingers


def get_gesture(f):
    thumb, index, middle, ring, pinky = f
    if f == [1,1,1,1,1]: return "PALM"
    if index and middle and not ring and not pinky: return "PEACE"
    if thumb and index and not middle and not ring and not pinky: return "OK"
    if middle and not index and not ring and not pinky: return "MIDDLE"
    if index and pinky and not middle and not ring: return "YO"
    return None

def get_xy_direction(hand):
    index_tip  = hand.landmark[8]
    middle_tip = hand.landmark[12]

    dx = index_tip.x - middle_tip.x
    dy = index_tip.y - middle_tip.y

    angle = math.degrees(math.atan2(dy, dx))

    # same zones as joystick
    if -45 <= angle <= 45:
        return "RIGHT"
    if 45 < angle <= 135:
        return "DOWN"
    if angle > 135 or angle < -135:
        return "LEFT"
    if -135 <= angle < -45:
        return "UP"

    return None


def get_thumb_front_back(hand):
    tip = hand.landmark[4]
    pip = hand.landmark[3]

    dx = tip.x - pip.x
    dy = tip.y - pip.y

    angle = math.degrees(math.atan2(dy, dx))

    if angle > 40:
        return "FRONT"
    if angle < -40:
        return "BACK"
    return None



cap = cv2.VideoCapture(0)

with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as hands:

    while True:
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        direction_text = ""

        if results.multi_hand_landmarks:

            hand = results.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            fingers = detect_fingers(hand)
            thumb_up, index_up, middle_up, ring_up, pinky_up = fingers
            gesture = get_gesture(fingers)
            t = time.time()

            if gesture == "PALM":
                if palm_hold_start is None:
                    palm_hold_start = t
                elif t - palm_hold_start >= HOLD_TIME:
                    GestureMode = not GestureMode
                    speed_mode = False
                    palm_hold_start = None
                    show_message("GESTURE MODE ON" if GestureMode else "GESTURE MODE OFF")
            else:
                palm_hold_start = None

            if GestureMode:

                if gesture == "PEACE" and t - last_cmd_time > CMD_COOLDOWN:
                    speed_mode = not speed_mode
                    last_cmd_time = t
                    show_message("Speed Mode ON" if speed_mode else "Speed Mode OFF")

                if speed_mode:
                    d = math.dist(
                        (hand.landmark[4].x, hand.landmark[4].y),
                        (hand.landmark[8].x, hand.landmark[8].y)
                    )
                    speed_val = min(int((d / 0.35) * 100), 100)
                    show_message(f"SPEED {speed_val}")

                if gesture == "OK" and t - last_cmd_time > CMD_COOLDOWN:
                    filename = f"screenshot_{int(t)}.png"
                    cv2.imwrite(filename, frame)
                    last_cmd_time = t
                    show_message("Screenshot Saved")

                if gesture == "MIDDLE" and t - last_cmd_time > CMD_COOLDOWN:
                    show_message("EMERGENCY SHUTDOWN")
                    cv2.imshow("Gesture System v12.0", frame)
                    cv2.waitKey(300)
                    break

                if gesture == "YO" and t - last_cmd_time > CMD_COOLDOWN:
                    last_cmd_time = t
                    show_message("FLIP")

                direction_text = "GESTURE MODE"
            else:

                if gesture == "YO" and t - last_cmd_time > CMD_COOLDOWN:
                    last_cmd_time = t
                    if trace_mode:
                        save_trace_image(trace_points, frame.shape)
                    trace_mode = not trace_mode
                    trace_points.clear()
                    show_message("TRACE MODE ON" if trace_mode else "TRACE MODE OFF")

                if trace_mode:
                    direction_text = "TRACE MODE"

                else:
                    if index_up and middle_up:
                        direction_text = get_xy_direction(hand)

                    else:
                        direction_text = get_thumb_front_back(hand)


        if trace_mode and results.multi_hand_landmarks:
            tip = hand.landmark[8]
            h, w, _ = frame.shape
            trace_points.append((int(tip.x*w), int(tip.y*h)))

        for i in range(1, len(trace_points)):
            cv2.line(frame, trace_points[i-1], trace_points[i], (0,255,0), 4)

        if time.time() < message_until:
            cv2.putText(frame, message_text, (30,70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0,255,0), 3)

        if direction_text:
            cv2.putText(frame, direction_text, (30,140),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0,128,255), 3)

        cv2.imshow("Gesture System v12.0", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
