import cv2
import numpy as np
import time

# Initialize the webcam
cap = cv2.VideoCapture(0)

# Give the camera time to warm up and capture the background
print("Capturing background... Please move out of the frame.")
time.sleep(3)
background = 0

for i in range(60):
    ret, background = cap.read()

# Flip the background (standard for webcams)
background = np.flip(background, axis=1)

print("Background captured! You can now enter with your 'cloak'.")

while cap.isOpened():
    ret, img = cap.read()
    if not ret:
        break

    # Flip the image to match the background
    img = np.flip(img, axis=1)

    # Convert BGR to HSV (Hue, Saturation, Value) for better color detection
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Define the color range for the cloak (this is for a RED cloth)
    # Red has two ranges in HSV
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)

    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

    # Combine both masks for red color
    mask = mask1 + mask2

    # Refine the mask (remove small noise)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)

    # Create an inverted mask to segment out the cloak from the frame
    mask_inv = cv2.bitwise_not(mask)

    # Segment the cloak out and replace with background
    res1 = cv2.bitwise_and(background, background, mask=mask)

    # Segment the rest of the image
    res2 = cv2.bitwise_and(img, img, mask=mask_inv)

    # Combine the two results
    final_output = cv2.addWeighted(res1, 1, res2, 1, 0)

    cv2.imshow("Invisibility Cloak", final_output)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()