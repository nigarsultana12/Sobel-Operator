
import cv2 
import numpy as np 
import matplotlib.pyplot as plt 
image_path = 'Image Path' 
img = cv2.imread(image_path) 
if img is None: 
print("Error: Image not found!") 
else: 
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) 
sobel_x = np.array([ 
[-1, 0, 1], 
[-2, 0, 2], 
[-1, 0, 1] 
]) 
 
    sobel_y = np.array([ 
        [-1, -2, -1], 
        [ 0,  0,  0], 
        [ 1,  2,  1] 
    ]) 
 
    def manual_convolution(image, kernel): 
        k = kernel.shape[0] 
        pad = k // 2 
 
        padded = np.pad(image, ((pad, pad), (pad, pad)), mode='constant') 
        output = np.zeros_like(image, dtype=np.float64) 
 
        for i in range(image.shape[0]): 
            for j in range(image.shape[1]): 
                region = padded[i:i+k, j:j+k] 
                output[i, j] = np.sum(region * kernel) 
 
        return output 
    Gx = manual_convolution(gray, sobel_x)    
    Gy = manual_convolution(gray, sobel_y)    
 
    gradient_magnitude = np.sqrt(Gx**2 + Gy**2) 
    gradient_magnitude = np.clip(gradient_magnitude, 0, 255).astype(np.uint8) 
 
    plt.figure(figsize=(18,6)) 
 
    plt.subplot(1,3,1) 
    plt.imshow(gray, cmap='gray') 
    plt.title("Original Grayscale") 
    plt.axis("off") 
 
    plt.subplot(1,3,2) 
    plt.imshow(Gx.astype(np.uint8), cmap='gray') 
    plt.title("Sobel X (Horizontal Edges)") 
    plt.axis("off") 
 
    plt.subplot(1,3,3) 
    plt.imshow(Gy.astype(np.uint8), cmap='gray') 
    plt.title("Sobel Y (Vertical Edges)") 
    plt.axis("off") 
 
    plt.figure(figsize=(6,6)) 
    plt.imshow(gradient_magnitude, cmap='gray') 
    plt.title("Gradient Magnitude (Sobel Edges)") 
plt.axis("off") 
plt.show()
