import os
import torch
from ultralytics import YOLO

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
NEW_CACHE_DIR = r"D:\SD_Models_New"
os.environ["HUGGINGFACE_HUB_CACHE"] = NEW_CACHE_DIR

GEN_OUTPUT_ROOT = r'D:\YOLOxiangmu\train\images_generated'
YOLO_MODEL_PATH = 'yolov8n.pt'


def main():
    from diffusers import StableDiffusionPipeline

    tasks = [
        {
            "name": "Tomato_Yellow_Virus",
            "prompt": "Tomato leaf with yellow leaf curl virus, yellow edges, shriveled texture, high resolution",
            "count": 5
        },
        {
            "name": "Grape_Black_Rot",
            "prompt": "Grape leaf with black rot spots, circular necrotic lesions, macro photography",
            "count": 5
        }
    ]

    try:
        print(f"正在加载 Diffusion 模型...")
        pipe = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            torch_dtype=torch.float16
        ).to("cuda")
        pipe.enable_attention_slicing()

        for task in tasks:
            save_dir = os.path.join(GEN_OUTPUT_ROOT, task["name"])
            os.makedirs(save_dir, exist_ok=True)

            print(f"\n正在生成 {task['name']}...")
            for i in range(task["count"]):
                image = pipe(task["prompt"], num_inference_steps=25).images[0]
                image.save(os.path.join(save_dir, f"gen_{i:03d}.jpg"))

        del pipe
        torch.cuda.empty_cache()
        print("\n生成阶段完成，显存已释放。")

    except Exception as e:
        print(f"生成出错: {e}")
        return

    print("\n--- 启动 YOLOv8 目标检测 ---")
    model = YOLO(YOLO_MODEL_PATH)

    results = model.predict(
        source=GEN_OUTPUT_ROOT,
        save=True,
        conf=0.25,
        project='D:/YOLOxiangmu/runs/detect',
        name='diffusion_batch_test'
    )

    print(f"\n全部完成！")
    print(f"生成的原始图在: {GEN_OUTPUT_ROOT}")
    print(f"带有检测框的结果在: D:/YOLOxiangmu/runs/detect/diffusion_batch_test")


if __name__ == "__main__":
    main()