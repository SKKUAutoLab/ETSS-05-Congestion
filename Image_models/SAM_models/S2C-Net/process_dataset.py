import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.io import savemat
def parse_args():
    parser = argparse.ArgumentParser(description="Generate a synthetic TMS-compatible counting dataset")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--train-images", type=int, default=64)
    parser.add_argument("--val-images", type=int, default=16)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--min-count", type=int, default=24)
    parser.add_argument("--max-count", type=int, default=80)
    parser.add_argument("--min-radius", type=int, default=2)
    parser.add_argument("--max-radius", type=int, default=5)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.train_images < 1 or args.val_images < 1:
        parser.error("--train-images and --val-images must be positive")
    if min(args.width, args.height) < 256:
        parser.error("--width and --height must be at least 256 for the configured training crop")
    if args.min_count < 0 or args.max_count < args.min_count:
        parser.error("count limits must satisfy 0 <= --min-count <= --max-count")
    if args.min_radius < 1 or args.max_radius < args.min_radius:
        parser.error("radius limits must satisfy 1 <= --min-radius <= --max-radius")
    if args.max_radius + 3 >= min(args.width, args.height) // 2:
        parser.error("--max-radius is too large for the requested image dimensions")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100")
    return args
def create_background(rng, width, height):
    coarse_height = max(2, height // 32)
    coarse_width = max(2, width // 32)
    coarse = rng.normal(0.0, 1.0, (coarse_height, coarse_width))
    coarse_span = float(np.ptp(coarse))
    coarse = np.zeros_like(coarse) if coarse_span == 0.0 else (coarse - coarse.min()) * (255.0 / coarse_span)
    resampling = Image.Resampling.BICUBIC if hasattr(Image, "Resampling") else Image.BICUBIC
    texture = np.asarray(Image.fromarray(coarse.astype(np.uint8)).resize((width, height), resampling), dtype=np.float32)
    texture = (texture - 127.5) / 127.5
    base_color = rng.uniform(np.array([65.0, 72.0, 62.0]), np.array([165.0, 172.0, 155.0]))
    texture_strength = rng.uniform(18.0, 38.0, (1, 1, 3))
    fine_noise = rng.normal(0.0, 7.0, (height, width, 1))
    pixels = base_color.reshape(1, 1, 3) + texture[:, :, None] * texture_strength + fine_noise
    canvas = Image.fromarray(np.clip(pixels, 0.0, 255.0).astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(canvas, "RGBA")
    for _ in range(int(rng.integers(2, 6))):
        shade = int(rng.integers(55, 180))
        alpha = int(rng.integers(12, 35))
        if rng.random() < 0.5:
            x_start = int(rng.integers(-width // 4, width + width // 4))
            x_end = int(rng.integers(-width // 4, width + width // 4))
            draw.line([(x_start, 0), (x_end, height)], fill=(shade, shade, shade, alpha), width=int(rng.integers(4, 18)))
        else:
            y_start = int(rng.integers(-height // 4, height + height // 4))
            y_end = int(rng.integers(-height // 4, height + height // 4))
            draw.line([(0, y_start), (width, y_end)], fill=(shade, shade, shade, alpha), width=int(rng.integers(4, 18)))
    return canvas.filter(ImageFilter.GaussianBlur(radius=0.35))
def sample_points(rng, count, width, height, max_radius):
    margin = max_radius + 3
    minimum_distance = max(6, max_radius * 2 + 2)
    minimum_distance_squared = minimum_distance * minimum_distance
    points = []
    attempts = 0
    maximum_attempts = max(200, count * 200)
    while len(points) < count and attempts < maximum_attempts:
        x = int(rng.integers(margin, width - margin))
        y = int(rng.integers(margin, height - margin))
        if all((x - previous_x) ** 2 + (y - previous_y) ** 2 >= minimum_distance_squared for previous_x, previous_y in points):
            points.append((x, y))
        attempts += 1
    while len(points) < count:
        points.append((int(rng.integers(margin, width - margin)), int(rng.integers(margin, height - margin))))
    return np.asarray(points, dtype=np.float32).reshape(count, 2)
def draw_targets(image, rng, points, min_radius, max_radius):
    draw = ImageDraw.Draw(image, "RGBA")
    palette = ((246, 220, 92, 255), (232, 239, 225, 255), (219, 128, 72, 255), (116, 190, 221, 255))
    for x_value, y_value in points:
        x = int(x_value)
        y = int(y_value)
        radius = int(rng.integers(min_radius, max_radius + 1))
        color = palette[int(rng.integers(0, len(palette)))]
        draw.ellipse([x - radius, y - radius + 1, x + radius + 2, y + radius + 3], fill=(18, 20, 18, 120))
        if rng.random() < 0.55:
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=color, outline=(248, 248, 240, 210), width=1)
        else:
            draw.rounded_rectangle([x - radius, y - radius, x + radius, y + radius], radius=1, fill=color, outline=(248, 248, 240, 210), width=1)
        draw.point((x, y), fill=(255, 255, 255, 255))
def create_sample(rng, width, height, min_count, max_count, min_radius, max_radius):
    count = int(rng.integers(min_count, max_count + 1))
    points = sample_points(rng, count, width, height, max_radius)
    image = create_background(rng, width, height)
    draw_targets(image, rng, points, min_radius, max_radius)
    sub_points = np.zeros((count, 4), dtype=np.float32)
    sub_points[:, 0] = np.arange(1, count + 1, dtype=np.float32)
    sub_points[:, 1] = 1.0
    sub_points[:, 2:4] = points
    return image, sub_points
def prepare_split(output_dir, split):
    image_dir = output_dir / f"{split}_data" / "images"
    ground_truth_dir = output_dir / f"{split}_data" / "ground-truth"
    image_dir.mkdir(parents=True, exist_ok=True)
    ground_truth_dir.mkdir(parents=True, exist_ok=True)
    for path in image_dir.glob(f"SeSynthetic_{split}_*.jpg"):
        path.unlink()
    for path in ground_truth_dir.glob(f"SeSynthetic_{split}_*.mat"):
        path.unlink()
    return image_dir, ground_truth_dir
def generate_split(output_dir, split, image_count, rng, args):
    image_dir, ground_truth_dir = prepare_split(output_dir, split)
    total_points = 0
    for index in range(1, image_count + 1):
        image, sub_points = create_sample(rng, args.width, args.height, args.min_count, args.max_count, args.min_radius, args.max_radius)
        name = f"SeSynthetic_{split}_{index:05d}"
        image.save(image_dir / f"{name}.jpg", format="JPEG", quality=args.jpeg_quality, subsampling=0)
        savemat(ground_truth_dir / f"{name}.mat", {"sub_points": sub_points}, do_compression=True)
        total_points += len(sub_points)
    return total_points
def main():
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    train_seed, val_seed = np.random.SeedSequence(args.seed).spawn(2)
    train_points = generate_split(output_dir, "train", args.train_images, np.random.default_rng(train_seed), args)
    val_points = generate_split(output_dir, "val", args.val_images, np.random.default_rng(val_seed), args)
    print(f"Generated {args.train_images} training images with {train_points} points and {args.val_images} validation images with {val_points} points in {output_dir}")
if __name__ == "__main__":
    main()
