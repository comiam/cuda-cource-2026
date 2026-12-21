import cv2
import numpy as np

img = cv2.imread("data/input.png", cv2.IMREAD_GRAYSCALE)

gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)

reference = np.sqrt(gx**2 + gy**2)
reference = np.clip(np.floor(reference + 0.5), 0, 255)
reference = reference.astype(np.uint8)

reference[0, :] = 0
reference[-1, :] = 0
reference[:, 0] = 0
reference[:, -1] = 0

cv2.imwrite("reference.png", reference)
