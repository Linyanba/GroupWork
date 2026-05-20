import cv2
import numpy as np
import glob
import os


IMAGE_FOLDER = "ninepic"       
IMAGE_FORMAT = "*.jpg"         
SAVE_NAME = "拼接结果.png"     
COLS = 3                     

def safe_imread(path):
    try:
        arr = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img
    except:
        return None

img_paths = sorted(glob.glob(os.path.join(IMAGE_FOLDER, IMAGE_FORMAT)))
images = [safe_imread(p) for p in img_paths]
images = [img for img in images if img is not None]

if len(images) == 0:
    print("❌ 没找到图片，请检查文件夹和格式")
    exit()


h, w = images[0].shape[:2]
images_resized = [cv2.resize(img, (w, h)) for img in images]


rows = []
row = []
for img in images_resized:
    row.append(img)
    if len(row) == COLS:
        rows.append(np.hstack(row))
        row = []
if row:
    rows.append(np.hstack(row))
final_img = np.vstack(rows)

cv2.imencode('.png', final_img)[1].tofile(SAVE_NAME)
print(f"✅ 拼图成功！已保存：{SAVE_NAME}")