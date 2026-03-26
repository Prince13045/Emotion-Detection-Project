from tensorflow.keras.models import load_model
import cv2
import numpy as np

face_classcifier = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

classcifier = load_model("C:/emotion_detection/emotion_model.keras")

emotion_labels = ['Angry','Disgust','Fear','Happy','Neutral','Sad','Surprise']

cap = cv2.VideoCapture(0)

while True:
    _, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_classcifier.detectMultiScale(gray)

    for (x,y,w,h) in faces:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,255),2)

        roi = frame[y:y+h, x:x+w]
        roi = cv2.resize(roi, (224, 224))
        roi = roi.astype("float32") / 255.0
        roi = np.expand_dims(roi, axis=0)

        prediction = classcifier(roi, training=False)
        prediction = prediction.numpy()[0]

        label = emotion_labels[np.argmax(prediction)]

        cv2.putText(frame, label, (x,y),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow('Emotion Detector', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()