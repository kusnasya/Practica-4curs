import os
from dotenv import load_dotenv
import cv2
import numpy as np
from pathlib import Path
load_dotenv()

ROBOFLOW_WORKSPACE = os.getenv("ROBOFLOW_WORKSPACE")
ROBOFLOW_PROJECT = os.getenv("ROBOFLOW_PROJECT")
ROBOFLOW_VERSION = os.getenv("ROBOFLOW_VERSION")


def download_roboflow_dataset(output_dir: str = "samples/roboflow_dataset") -> list:
    from roboflow import Roboflow

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Downloading dataset from Roboflow...")
    print(f"   Workspace: {ROBOFLOW_WORKSPACE}")
    print(f"   Project: {ROBOFLOW_PROJECT}")
    print(f"   Version: {ROBOFLOW_VERSION}")

    try:
        rf = Roboflow(api_key="nSNGGTrttmxHVdB0j6kc")
        project = rf.workspace(ROBOFLOW_WORKSPACE).project(ROBOFLOW_PROJECT)
        version = project.version(ROBOFLOW_VERSION)

        dataset = version.download("yolov8", location=str(output_path))

        test_images_dir = output_path / "test" / "images"
        if not test_images_dir.exists():
            test_images_dir = output_path / "valid" / "images"

        if test_images_dir.exists():
            images = sorted([str(p) for p in test_images_dir.glob("*.jpg")])
            images.extend(sorted([str(p) for p in test_images_dir.glob("*.png")]))
            print(f"Found {len(images)} test images")
            return images
        else:
            all_images = []
            for split in ["train", "valid", "test"]:
                split_dir = output_path / split / "images"
                if split_dir.exists():
                    all_images.extend([str(p) for p in split_dir.glob("*.jpg")])
                    all_images.extend([str(p) for p in split_dir.glob("*.png")])
            print(f"Found {len(all_images)} images total")
            return sorted(all_images)[:20]

    except Exception as e:
        print(f"Error downloading from Roboflow: {e}")
        return []


def create_test_video(image_paths: list, output_path: str = "samples/test_pizza.mp4",
                      fps: int = 2, frame_duration: int = 2) -> str:
    if not image_paths:
        print("No images to create video from!")
        return None

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    first_img = cv2.imread(image_paths[0])
    if first_img is None:
        print(f"Cannot read image: {image_paths[0]}")
        return None

    target_width = 640
    target_height = 480

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output_file), fourcc, fps, (target_width, target_height))

    frames_per_image = fps * frame_duration

    print(f"Creating test video...")
    print(f"   Images: {len(image_paths)}")
    print(f"   FPS: {fps}")
    print(f"   Duration per image: {frame_duration}s")
    print(f"   Total duration: ~{len(image_paths) * frame_duration}s")

    for img_path in image_paths:
        img = cv2.imread(img_path)
        if img is None:
            print(f"   Skipping unreadable image: {img_path}")
            continue

        img_resized = cv2.resize(img, (target_width, target_height))

        for _ in range(frames_per_image):
            writer.write(img_resized)

        print(f"   Added: {Path(img_path).name}")

    writer.release()

    print(f"Video created: {output_path}")
    return str(output_file)


def main():
    print("=" * 60)
    print("Pizza Detection - Roboflow Dataset Downloader")
    print("=" * 60)

    print("\nDownloading from Roboflow Count Pizza dataset...")
    images = download_roboflow_dataset()

    if not images:
        print("\nNo images downloaded.")
        return

    print(f"\nGot {len(images)} images")

    video_images = images[:20]
    video_path = create_test_video(video_images)

    if video_path:
        print("\n" + "=" * 60)
        print("Setup complete!")
        print(f"   Dataset images: {len(images)}")
        print(f"   Test video: {video_path}")
        print("   Run: uv run streamlit run main.py")
        print("=" * 60)


if __name__ == "__main__":
    main()
