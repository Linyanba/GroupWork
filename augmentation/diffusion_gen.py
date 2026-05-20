import os
import torch
from diffusers import StableDiffusionPipeline

# 镜像与缓存路径配置
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
NEW_CACHE_DIR = r"D:\SD_Models_New"
os.environ["HUGGINGFACE_HUB_CACHE"] = NEW_CACHE_DIR

# 图片输出根目录
GEN_OUTPUT_ROOT = r'D:\YOLOxiangmu\train\images_generated'

# 生成任务列表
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


def main():
    try:
        print(f"正在加载 Stable Diffusion 模型...")
        # 加载模型
        pipe = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            torch_dtype=torch.float16
        ).to("cuda")
        pipe.enable_attention_slicing()

        # 批量生成图片
        for task in tasks:
            save_dir = os.path.join(GEN_OUTPUT_ROOT, task["name"])
            os.makedirs(save_dir, exist_ok=True)
            print(f"\n开始生成 {task['name']} 图像...")

            for i in range(task["count"]):
                img = pipe(task["prompt"], num_inference_steps=25).images[0]
                img.save(os.path.join(save_dir, f"gen_{i:03d}.jpg"))
                print(f"已保存: gen_{i:03d}.jpg")

        # 释放显存
        del pipe
        torch.cuda.empty_cache()
        print("\n所有图像生成完成！")
        print(f"保存路径：{GEN_OUTPUT_ROOT}")

    except Exception as e:
        print(f"图像生成失败：{e}")


if __name__ == "__main__":
    main()