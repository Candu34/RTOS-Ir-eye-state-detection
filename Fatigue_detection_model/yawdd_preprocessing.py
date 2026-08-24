import cv2
import numpy as np
import os
import kagglehub

path = kagglehub.dataset_download("enider/yawdd-dataset")
print("Dataset path:", path)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

images = []
labels = []

for root, dirs, files in os.walk(path):
    category = os.path.basename(root).lower()
    

    is_yawning_label = 1 if "yawning" in category else 0

    is_eye_closed_label = 0 

    for file in files:
        if file.endswith(".avi"):
            video_path = os.path.join(root, file)
            cap = cv2.VideoCapture(video_path)
            
            print(f"Processing {category}: {file}")
            count = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret or count > 300: break
                
                if count % 10 == 0: 
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                    
                    for (x, y, w, h) in faces:
                        face_roi = gray[y:y+h, x:x+w]
                        face_resized = cv2.resize(face_roi, (64, 64))
                        
                        images.append(face_resized)
                        labels.append([is_eye_closed_label, is_yawning_label])
                count += 1
            cap.release()


np.save("X_data.npy", np.array(images))
np.save("y_data.npy", np.array(labels))
print(f"Extraction complete! Saved {len(images)} images.")