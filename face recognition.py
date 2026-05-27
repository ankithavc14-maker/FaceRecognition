import cv2
import numpy as np
import face_recognition

# Load the known face encodings
known_face_encodings = []
known_face_names = []

# Load the image of the person we want to recognize
image_to_recognize = face_recognition.load_image_file("image_to_recognize.jpg")

# Convert the image to RGB
image_to_recognize = cv2.cvtColor(image_to_recognize, cv2.COLOR_BGR2RGB)

# Find all the faces in the image
face_locations = face_recognition.face_locations(image_to_recognize)

# Get the encodings for all the faces in the image
face_encodings = face_recognition.face_encodings(image_to_recognize, face_locations)

# Loop through each face in the image
for face_encoding in face_encodings:

    # Check if the face matches any of the known faces
    matches = face_recognition.compare_faces(known_face_encodings, face_encoding)

    # If there is a match, print the name of the person
    if True in matches:
        first_match_index = matches.index(True)
        name = known_face_names[first_match_index]
        print(f"Found {name} in the image!")

    # Otherwise, print that the face is not known
    else:
        print("Unknown face")

# Display the image
cv2.imshow("Image", image_to_recognize)
cv2.waitKey(0)
cv2.destroyAllWindows()