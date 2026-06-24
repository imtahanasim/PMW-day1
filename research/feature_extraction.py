import cv2
import os

def extract_heritage_features(image_path):
    print(f"[Initializing] Processing image: {image_path}")
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"[Error] Image not found at {image_path}. Please provide a valid path.")
        return
        
    # Read image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    # Initialize ORB detector (The open-source foundation for photogrammetry feature matching)
    orb = cv2.ORB_create(nfeatures=1500)
    
    # Find keypoints and descriptors
    keypoints, descriptors = orb.detectAndCompute(img, None)
    print(f"[Success] Extracted {len(keypoints)} geometric vertices/feature points.")
    
    # Draw keypoints on the image
    output_img = cv2.drawKeypoints(img, keypoints, None, color=(0, 255, 0), flags=0)
    
    # Save output
    output_path = "research/output_features.png"
    cv2.imwrite(output_path, output_img)
    print(f"[Output Saved] Keypoint visualization saved to: {output_path}")

if __name__ == "__main__":
    # Creates a dummy image if you run it without an input image to prevent failure
    dummy_path = "research/heritage_sample.png"
    if not os.path.exists(dummy_path):
        import numpy as np
        # Generate a geometric matrix simulating an architectural structure layout
        checkerboard = np.kron([[1, 0] * 4, [0, 1] * 4] * 4, np.ones((30, 30))) * 255
        cv2.imwrite(dummy_path, checkerboard)
        
    extract_heritage_features(dummy_path)