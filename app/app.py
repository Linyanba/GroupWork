import streamlit as st
from ultralytics import YOLO
from PIL import Image

# 模型路径（和best.pt放同一文件夹）
MODEL_PATH = "best.pt"

# 你的病害类别，和yaml严格对应
CLASS_NAMES = [
    "Apple_leaf",
    "Apple_scab",
    "Bacterial_spot",
    "Black_rot",
    "Blueberry_leaf",
    "Cedar_apple_rust",
    "Cherry_leaf",
    "Corn_leaf_blight",
    "Corn_common_rust",
    "Corn_gray_leaf_spot",
    "Grape_black_rot",
    "Grape_esca",
    "Grape_leaf_blight",
    "Orange_haunglongbing",
    "Peach_bacterial_spot",
    "Pepper_bacterial_spot",
    "Potato_early_blight",
    "Soybean_leaf"
]

# 加载模型
@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)
model = load_model()

# 网页UI
st.set_page_config(page_title="作物病害检测系统", layout="wide")
st.title("🌱 YOLOv5 作物病害检测系统")
st.write("上传叶片图片自动识别病害")

uploaded_file = st.file_uploader("上传图片", type=["jpg","jpeg","png"])

if uploaded_file:
    img = Image.open(uploaded_file)
    st.image(img, caption="原图", use_column_width=True)
    if st.button("开始检测"):
        res = model(img, conf=0.25)
        res_img = res[0].plot()
        st.image(res_img, caption="检测结果", use_column_width=True)
        st.subheader("检测详情")
        for box in res[0].boxes:
            cid = int(box.cls[0])
            conf = float(box.conf[0])
            st.success(f"{CLASS_NAMES[cid]} 置信度：{conf:.2f}")