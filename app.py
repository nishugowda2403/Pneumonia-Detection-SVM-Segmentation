import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import gradio as gr

# ---------------- CONFIG ----------------
# Update this to point to your dataset folder name
# If your folder is named 'dataset', change this to: DATA_DIR = "dataset"
DATA_DIR = "chest_xray" 
MODEL_PATH = "svm_pneumonia_model.pkl"
FEATURES_CACHE = "features_cache.npz"
IMG_SIZE = (224, 224)
LBP_RADIUS = 3
LBP_POINTS = 8 * LBP_RADIUS


# ---------------- PREPROCESSING ----------------
def preprocess_for_model(path=None, img_array=None):
    if path is not None:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    else:
        # Convert RGB to Gray if coming from Gradio
        if len(img_array.shape) == 3:
            img = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            img = img_array

    if img is None:
        return None

    img = cv2.resize(img, IMG_SIZE)
    img = cv2.GaussianBlur(img, (3, 3), 0)

    # CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply(img)

    img = img.astype('float32') / 255.0
    return img


# ---------------- FEATURE EXTRACTION ----------------
def extract_hog(img):
    return hog(img, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), block_norm='L2-Hys',
               feature_vector=True)


def extract_lbp(img):
    lbp = local_binary_pattern(img, LBP_POINTS, LBP_RADIUS, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=LBP_POINTS + 2, range=(0, LBP_POINTS + 2))
    hist = hist.astype('float32')
    hist /= (hist.sum() + 1e-7)
    return hist


def extract_glcm(img):
    img_uint8 = (img * 255).astype('uint8')
    glcm = graycomatrix(img_uint8, distances=[1, 2],
                        angles=[0, np.pi / 4, np.pi / 2],
                        levels=256, symmetric=True, normed=True)
    props = ['contrast', 'dissimilarity', 'homogeneity', 'ASM', 'energy', 'correlation']
    feats = [graycoprops(glcm, p).mean() for p in props]
    return np.array(feats, dtype='float32')


def extract_stats(img):
    arr = img.ravel()
    return np.array([arr.mean(), arr.std(), arr.min(), arr.max(),
                     np.percentile(arr, 25), np.percentile(arr, 75)], dtype='float32')


def extract_features_from_preprocessed(img):
    if img is None:
        return None
    hog_feat = extract_hog(img)
    lbp_feat = extract_lbp(img)
    glcm_feat = extract_glcm(img)
    stats_feat = extract_stats(img)
    return np.hstack([hog_feat, lbp_feat, glcm_feat, stats_feat])


# ---------------- SEGMENTATION ALGORITHMS ----------------
def segment_otsu(pre_img):
    img = (pre_img * 255).astype('uint8')
    _, th = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)


def segment_adaptive(pre_img):
    img = (pre_img * 255).astype('uint8')
    adaptive = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, 51, 5)
    kernel = np.ones((7, 7), np.uint8)
    return cv2.morphologyEx(adaptive, cv2.MORPH_CLOSE, kernel)


def segment_watershed(pre_img):
    img = (pre_img * 255).astype('uint8')
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = np.ones((3, 3), np.uint8)
    closing = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    sure_bg = cv2.dilate(closing, kernel, iterations=3)

    dist = cv2.distanceTransform(closing, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist, 0.3 * dist.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers += 1
    markers[unknown == 255] = 0

    # Watershed requires 3-channel image
    color_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(color_img, markers)

    seg = np.zeros_like(img)
    seg[markers == -1] = 255  # Mark boundaries
    # You might want to return sure_fg or markers depending on visualization needs
    # For now returning the boundaries + foreground hint
    seg[markers > 1] = 255 
    return seg


# ---------------- TRAINING & PREDICTION ----------------
svm_model = None

def load_or_train_model():
    global svm_model
    
    # 1. Check if model exists
    if os.path.exists(MODEL_PATH):
        print(f"Loading existing model from {MODEL_PATH}...")
        svm_model = joblib.load(MODEL_PATH)
        return

    # 2. If no model, we must train (Requires Dataset)
    print("Model not found. Starting training process...")
    
    # Helper to load paths
    def load_dataset_paths(base_dir):
        pairs = []
        if not os.path.exists(base_dir):
            print(f"ERROR: Dataset folder '{base_dir}' not found!")
            return []
            
        for split in ['train', 'val', 'test']:
            sp = os.path.join(base_dir, split)
            if not os.path.isdir(sp): continue
            for label in ['NORMAL', 'PNEUMONIA']:
                lp = os.path.join(sp, label)
                if not os.path.isdir(lp): continue
                for f in os.listdir(lp):
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        pairs.append((os.path.join(lp, f), label))
        return pairs

    dataset = load_dataset_paths(DATA_DIR)
    if len(dataset) == 0:
        print("No images found. Please ensure 'DATA_DIR' points to the correct folder.")
        return

    # Feature Extraction Loop
    if os.path.exists(FEATURES_CACHE):
        print("Loading cached features...")
        cache = np.load(FEATURES_CACHE)
        X = cache['X']
        y = cache['y']
    else:
        X_list, y_list = [], []
        print(f"Extracting features from {len(dataset)} images...")
        for path, label in tqdm(dataset):
            img = preprocess_for_model(path=path)
            if img is None: continue
            feat = extract_features_from_preprocessed(img)
            if feat is None: continue
            X_list.append(feat)
            y_list.append(1 if label == 'PNEUMONIA' else 0)

        X = np.vstack(X_list)
        y = np.array(y_list)
        np.savez_compressed(FEATURES_CACHE, X=X, y=y)

    # Train SVM
    print("Training SVM...")
    # Use a pipeline with Scaler + SVM
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(kernel='rbf', probability=True, class_weight='balanced'))
    ])
    
    pipeline.fit(X, y)
    svm_model = pipeline
    joblib.dump(svm_model, MODEL_PATH)
    print("Training complete & model saved!")


def predict_fn(image, seg_method):
    global svm_model
    if svm_model is None:
        # Try to load model on first request
        load_or_train_model()
        if svm_model is None:
            return "Model Error: Dataset not found to train.", None, None

    # Preprocess
    pre_img = preprocess_for_model(img_array=image)
    
    # Predict
    feat = extract_features_from_preprocessed(pre_img).reshape(1, -1)
    pred_class = svm_model.predict(feat)[0]
    proba = svm_model.predict_proba(feat)[0][1]

    # Result String
    label = "PNEUMONIA" if pred_class == 1 else "NORMAL"
    conf = proba if pred_class == 1 else 1 - proba
    result_text = f"{label}\nConfidence: {conf*100:.2f}%"

    # Segmentation Logic
    mask = np.zeros_like(pre_img)
    if seg_method == 'Otsu':
        mask = segment_otsu(pre_img)
    elif seg_method == 'Adaptive':
        mask = segment_adaptive(pre_img)
    elif seg_method == 'Watershed':
        mask = segment_watershed(pre_img)

    return result_text, (pre_img * 255).astype('uint8'), (mask * 255).astype('uint8')


# ---------------- GRADIO APP ----------------
if __name__ == "__main__":
    # Ensure model is ready before launching UI (Optional, can be lazy loaded)
    # load_or_train_model() 

    app = gr.Interface(
        fn=predict_fn,
        inputs=[
            gr.Image(type="numpy", label="Upload Chest X-ray"),
            gr.Radio(["Otsu", "Adaptive", "Watershed"], label="Segmentation Method", value="Otsu")
        ],
        outputs=[
            gr.Textbox(label="Diagnosis Result"),
            gr.Image(label="Processed Image (CLAHE)"),
            gr.Image(label="Lung Segmentation Mask")
        ],
        title="Pneumonia Detection & Segmentation (SVM + ML)",
        description="Upload a chest X-ray to detect Pneumonia using Classical ML (HOG/LBP + SVM). Select a segmentation method to visualize lung regions."
    )
    
    app.launch()