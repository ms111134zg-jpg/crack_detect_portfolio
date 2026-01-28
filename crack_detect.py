from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Params:
    add_brightness: int =  50 
    threshold: int = 50
    ksize: int = 5
    h_ksize_1: int = 5
    h_ksize_2: int = 101


def save_img(save_img: np.ndarray, out_dir: Path, basename: str, extension: str) -> None:
    result_path = out_dir / f"{basename}_result{extension}"
    cv2.imwrite(result_path, save_img)
    print(f"saved: {result_path.name}")


def red_mask(gray_image: np.ndarray, binary_mask: np.ndarray) -> np.ndarray:

    color_img = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2BGR)
    mask = binary_mask > 0
    color_img[mask] = (0, 0, 255)
    return color_img


def read_gray(path: Path) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {path}")
    return img


def detect_binary(img_gray: np.ndarray, p: Params) -> np.ndarray:
    img = cv2.add(img_gray, p.add_brightness)
    img = cv2.GaussianBlur(img, (p.ksize, p.ksize), 0)
    img1 = cv2.GaussianBlur(img, (p.h_ksize_1, 1), 0)
    img2 = cv2.GaussianBlur(img, (p.h_ksize_2, 1), 0)

    img_diff = cv2.absdiff(img2, img1)

    _, binary = cv2.threshold(img_diff, p.threshold, 255, cv2.THRESH_BINARY)
    return binary   


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def process_folder(source_dir: Path, out_dir: Path, p: Params) -> None:
    ensure_dir(out_dir)

    for source in sorted(source_dir.iterdir()) : 
        if not source.is_file():
            continue

        basename = source.stem
        extension  = source.suffix

        img_gray = read_gray(source)
        binary = detect_binary(img_gray, p)
        result = red_mask(img_gray, binary)

        save_img(result, out_dir, basename, extension)





def main() -> None:
    p = Params(
        add_brightness=50,
        threshold=50,
        ksize=5,
        h_ksize_1=5,
        h_ksize_2=101
    )

    source_dir = Path("./source_images")
    out_dir = Path("./detect_results")

    process_folder(source_dir, out_dir, p)





if __name__ == "__main__":
    main()