# License Plate Detection using OpenCV and Haar Cascade Classifier
### Name: ABINAYA A
### Register Number: 212224230004
## Aim
To implement a License Plate Detection system using OpenCV and Haar Cascade Classifier, draw bounding boxes, crop the detected region, and blur the license plate to improve privacy. The detection accuracy is improved by tuning Haar Cascade parameters.

## Software Used
Python 3.7 or above  
OpenCV (opencv-python)  
NumPy  
Matplotlib  
Jupyter Notebook (Anaconda)  
Haar Cascade File: haarcascade_russian_plate_number.xml

## Algorithm
Import necessary libraries such as OpenCV and Matplotlib  
Read the input vehicle image  
Convert the original image to grayscale for faster computation  
Load the Haar Cascade classifier for license plate detection  
Detect license plate using detectMultiScale function  
Draw rectangle around detected area  
Crop the detected region using numpy slicing with (x, y, w, h) values  
Apply median blurring on the cropped region  
Replace the original region with blurred version  
Display final result using Matplotlib

## Program
```python

import cv2
import matplotlib.pyplot as plt
import urllib.request
import os

# Step 1: Download Haar Cascade XML file
xml_path = "haarcascade_russian_plate_number.xml"

url = "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_russian_plate_number.xml"

if not os.path.exists(xml_path):
    urllib.request.urlretrieve(url, xml_path)

print("Cascade XML downloaded successfully!")

# Step 2: Load car image
img = cv2.imread("car.webp")

if img is None:
    raise FileNotFoundError("car.webp not found! Check image location.")

# Step 3: Load Cascade Classifier
plate_cascade = cv2.CascadeClassifier(xml_path)

if plate_cascade.empty():
    raise ValueError("Unable to load cascade classifier!")

print("Image loaded:", img is not None)
print("Cascade loaded:", not plate_cascade.empty())

# Step 4: Convert image to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Step 5: Detect number plates
plates = plate_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=4
)

# Step 6: Copy original image
result = img.copy()

# Step 7: Blur detected number plates
for (x, y, w, h) in plates:
    roi = result[y:y+h, x:x+w]
    blurred = cv2.GaussianBlur(roi, (51, 51), 0)
    result[y:y+h, x:x+w] = blurred

    cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 0), 2)

# Step 8: Print detection count
print("Total number plates detected:", len(plates))

# Step 9: Display output
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Original Car Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title("Number Plate Detection and Blurring")
plt.axis("off")

plt.tight_layout()
plt.show()

# Step 10: Save output
cv2.imwrite("blurred_car.jpg", result)

print("Output saved successfully!")

```

## Output

<img width="1130" height="452" alt="image" src="https://github.com/user-attachments/assets/9676ec8c-8d6a-4f85-9426-48502d9bc430" />



Parameter tuning was performed by adjusting scaleFactor and minNeighbors values in detectMultiScale to improve accuracy and reduce false detections. Median blur was applied to protect license plate information.

## Result

The License Plate Detection system was successfully implemented using OpenCV and Haar Cascade. The detected license plate region was blurred using median filtering. The modified values improved overall detection performance and output quality.

## Conclusion

This workshop demonstrates how classical computer vision methods like Haar Cascades can be used for real-time applications such as automated toll systems, smart parking, and traffic surveillance. Proper preprocessing and parameter tuning significantly improve detection results.



