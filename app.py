import streamlit as st
import torch
import numpy as np
import os
import pickle
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="FaceTrace",
    page_icon="🔍",
    layout="centered"
)

st.title("FaceTrace – AI-Based Facial Recognition System")
st.markdown("Anti-Human Trafficking Facial Recognition Prototype")

# ---------------- CONFIG ---------------- #

DATA_FILE = "embeddings.pkl"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
THRESHOLD = 0.6

# ---------------- LOAD MODELS ---------------- #

@st.cache_resource
def load_models():
    mtcnn = MTCNN(image_size=160, margin=20, device=DEVICE)
    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(DEVICE)
    return mtcnn, resnet

mtcnn, resnet = load_models()

# ---------------- LOAD DATABASE ---------------- #

if os.path.exists(DATA_FILE):
    with open(DATA_FILE, "rb") as f:
        known_faces = pickle.load(f)
else:
    known_faces = {}

# ---------------- FUNCTIONS ---------------- #

def get_embedding(image):
    face = mtcnn(image)

    if face is None:
        return None

    face = face.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        embedding = resnet(face)

    embedding = embedding / embedding.norm()

    return embedding.cpu().numpy()[0]

def cosine_similarity(a, b):
    return np.dot(a, b)

def get_input_image():

    option = st.radio(
        "Choose Input Method",
        ["Upload Image", "Use Webcam"],
        horizontal=True
    )

    image = None

    if option == "Upload Image":

        uploaded_file = st.file_uploader(
            "Upload Image",
            type=["jpg","png","jpeg"]
        )

        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")

    elif option == "Use Webcam":

        camera_image = st.camera_input("Take a picture")

        if camera_image:
            image = Image.open(camera_image).convert("RGB")

    return image

# ---------------- SIDEBAR ---------------- #

st.sidebar.title("Navigation")

menu = st.sidebar.radio(
    "Select Page",
    ["Register Face","Recognize Face","Database"]
)

# ---------------- REGISTER FACE ---------------- #

if menu == "Register Face":

    st.subheader("Register New Face")

    name = st.text_input("Enter Person Name")

    image = get_input_image()

    if image is not None and name:

        embedding = get_embedding(image)

        if embedding is None:

            st.error("No face detected.")

        else:

            known_faces[name] = embedding

            with open(DATA_FILE,"wb") as f:
                pickle.dump(known_faces,f)

            st.success("Face Registered Successfully")

# ---------------- RECOGNITION ---------------- #

elif menu == "Recognize Face":

    st.subheader("Face Recognition")

    image = get_input_image()

    if image is not None:

        st.image(image, caption="Input Image", use_column_width=True)

        unknown_embedding = get_embedding(image)

        if unknown_embedding is None:

            st.error("No face detected")

        elif len(known_faces)==0:

            st.warning("No registered faces")

        else:

            best_match = None
            best_score = -1

            for name,stored_embedding in known_faces.items():

                score = cosine_similarity(
                    unknown_embedding,
                    stored_embedding
                )

                if score > best_score:
                    best_score = score
                    best_match = name

            col1,col2 = st.columns(2)

            with col1:

                if best_score >= THRESHOLD:

                    st.success(f"Match Found: {best_match}")

                else:

                    st.warning("No reliable match")

            with col2:

                st.metric("Similarity Score", f"{best_score:.4f}")

# ---------------- DATABASE VIEW ---------------- #

elif menu == "Database":

    st.subheader("Registered Faces")

    if len(known_faces)==0:

        st.info("No faces registered yet.")

    else:

        for name in known_faces.keys():
            st.write("•",name)



