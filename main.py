import numpy as np
import cv2 as cv
import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
import os
import time
import csv
from datetime import datetime

SURF_AVAILABLE = False
try:
    import imageio.v3 as iio
    from mahotas.features import surf

    SURF_AVAILABLE = True
except ImportError:
    print("Warning: mahotas/imageio not available. SURF experiments will be")
    print("skipped.")
    print("Install with: pip install mahotas imageio")

IMAGES = ['house.jpg', 'book.jpg', 'cat.jpg']
ROTATION_ANGLE = 45
BLUR_KERNEL = (9, 9)
SAVE_RESULTS = True
OUTPUT_DIR = 'results'


def check_images_exist():
    missing = [img for img in IMAGES if not os.path.exists(img)]
    if missing:
        raise FileNotFoundError(f"Missing images: {', '.join(missing)}")


def load_image(image_path):
    img = cv.imread(image_path, cv.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")
    return img


def load_image_for_surf(image_path):
    if not SURF_AVAILABLE:
        return None
    f = iio.imread(image_path)
    if f.ndim == 3:
        f = (0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]).astype(np.uint8)
    else:
        f = f.astype(np.uint8)
    return f


def apply_rotation(img, angle=45):
    """Apply rotation transformation."""
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv.getRotationMatrix2D(center, angle, 1.0)
    return cv.warpAffine(img, M, (w, h))


def apply_blur(img, kernel=(9, 9)):
    """Apply Gaussian blur."""
    return cv.GaussianBlur(img, kernel, 0)


def experiment_fast(img, image_name):
    fast = cv.FastFeatureDetector_create()
    start_time = time.time()
    kp_with = fast.detect(img, None)
    detection_time = time.time() - start_time
    img_with = cv.drawKeypoints(img, kp_with, None, color=(255, 0, 0))
    fast.setNonmaxSuppression(0)
    kp_without = fast.detect(img, None)
    img_without = cv.drawKeypoints(img, kp_without, None, color=(255, 0, 0))
    print(f"\n=== FAST - {image_name} ===")
    print(f"Threshold: {fast.getThreshold()}")
    print(f"Keypoints with NonmaxSuppression: {len(kp_with)}")
    print(f"Keypoints without NonmaxSuppression: {len(kp_without)}")
    print(f"Detection time: {detection_time * 1000:.2f} ms")
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(img_with, cmap='gray')
    plt.title('FAST mit NonmaxSuppression')
    plt.axis('off')
    plt.subplot(1, 2, 2)
    plt.imshow(img_without, cmap='gray')
    plt.title('FAST ohne NonmaxSuppression')
    plt.axis('off')
    if SAVE_RESULTS:
        plt.savefig(f'{OUTPUT_DIR}/fast_{image_name}.png', bbox_inches='tight', dpi=150)
    plt.close()
    return {'keypoints': len(kp_with), 'time_ms': detection_time * 1000}


def experiment_brief(img, image_name):
    try:
        fast = cv.FastFeatureDetector_create()
        brief = cv.xfeatures2d.BriefDescriptorExtractor_create()
    except AttributeError:
        print("Warning: BRIEF not available")
        return None
    start_time = time.time()
    kp = fast.detect(img, None)
    kp, des = brief.compute(img, kp)
    detection_time = time.time() - start_time
    print(f"\n=== BRIEF - {image_name} ===")
    print(f"Descriptor size: {brief.descriptorSize()}")
    print(f"Descriptor shape: {des.shape}")
    print(f"Number of keypoints: {len(kp)}")
    img_out = cv.drawKeypoints(img, kp, None, color=(255, 0, 0))
    plt.figure(figsize=(6, 6))
    plt.imshow(img_out, cmap='gray')
    plt.title('BRIEF Keypoints (FAST detector)')
    plt.axis('off')
    if SAVE_RESULTS:
        plt.savefig(f'{OUTPUT_DIR}/brief_{image_name}.png', bbox_inches='tight', dpi=150)
    plt.close()
    return {'keypoints': len(kp), 'time_ms': detection_time * 1000}


def experiment_orb(img, image_name):
    orb = cv.ORB_create()
    start_time = time.time()
    kp = orb.detect(img, None)
    kp, des = orb.compute(img, kp)
    detection_time = time.time() - start_time
    print(f"\n=== ORB - {image_name} ===")
    print(f"Number of keypoints: {len(kp)}")
    print(f"Descriptor shape: {des.shape}")
    print(f"Detection time: {detection_time * 1000:.2f} ms")
    img_out = cv.drawKeypoints(img, kp, None, color=(0, 255, 0),
                               flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    plt.figure(figsize=(6, 6))
    plt.imshow(img_out, cmap='gray')
    plt.title('ORB Keypoints')
    plt.axis('off')
    if SAVE_RESULTS:
        plt.savefig(f'{OUTPUT_DIR}/orb_{image_name}.png', bbox_inches='tight', dpi=150)
    plt.close()
    return {'keypoints': len(kp), 'time_ms': detection_time * 1000}


def experiment_surf(image_path, image_name):
    if not SURF_AVAILABLE:
        print(f"\n=== SURF - {image_name} ===")
        print("SURF skipped (mahotas not available)")
        return None
    f = load_image_for_surf(image_path)
    if f is None:
        return None
    start_time = time.time()
    spoints = surf.surf(f, 4, 6, 2)
    detection_time = time.time() - start_time
    print(f"\n=== SURF - {image_name} ===")
    print(f"Number of keypoints: {len(spoints)}")
    print(f"Detection time: {detection_time * 1000:.2f} ms")
    n = min(100, len(spoints))
    values = np.zeros(n, int)
    colors = np.array([(255, 0, 0)], dtype=np.uint8)
    vis = surf.show_surf(f, spoints[:n], values, colors)
    plt.figure(figsize=(6, 6))
    plt.imshow(vis, cmap='gray')
    plt.title('SURF Keypoints')
    plt.axis('off')
    if SAVE_RESULTS:
        plt.savefig(f'{OUTPUT_DIR}/surf_{image_name}.png', bbox_inches='tight', dpi=150)
        iio.imwrite(f'{OUTPUT_DIR}/surf_overlay_{image_name}.png', vis)
    plt.close()
    return {'keypoints': len(spoints), 'time_ms': detection_time * 1000}


def experiment_rotation_fast(img, image_name):
    fast = cv.FastFeatureDetector_create()
    rotated = apply_rotation(img, ROTATION_ANGLE)
    kp_orig = fast.detect(img, None)
    kp_rot = fast.detect(rotated, None)
    print(f"\n=== FAST Rotation - {image_name} ===")
    print(f"Original: {len(kp_orig)} keypoints")
    print(f"Rotated: {len(kp_rot)} keypoints")
    print(f"Keypoint retention: {len(kp_rot) / len(kp_orig) * 100:.1f}%")
    img1 = cv.drawKeypoints(img, kp_orig, None, color=(255, 0, 0))
    img2 = cv.drawKeypoints(rotated, kp_rot, None, color=(255, 0, 0))
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(img1, cmap='gray')
    plt.title('FAST (Original)')
    plt.axis('off')
    plt.subplot(1, 2, 2)
    plt.imshow(img2, cmap='gray')
    plt.title(f'FAST (Rotated {ROTATION_ANGLE}\u00b0)')
    plt.axis('off')
    if SAVE_RESULTS:
        plt.savefig(f'{OUTPUT_DIR}/fast_rotation_{image_name}.png',
                    bbox_inches='tight', dpi=150)
    plt.close()


def experiment_rotation_brief(img, image_name):
    try:
        fast = cv.FastFeatureDetector_create()
        brief = cv.xfeatures2d.BriefDescriptorExtractor_create()
    except AttributeError:
        print("Warning: BRIEF not available")
        return
    rotated = apply_rotation(img, ROTATION_ANGLE)
    kp_orig = fast.detect(img, None)
    kp_rot = fast.detect(rotated, None)
    kp_orig, des_orig = brief.compute(img, kp_orig)
    kp_rot, des_rot = brief.compute(rotated, kp_rot)
    print(f"\n=== BRIEF Rotation - {image_name} ===")
    print(f"Original: {len(kp_orig)} keypoints")
    print(f"Rotated: {len(kp_rot)} keypoints")
    print(f"Keypoint retention: {len(kp_rot) / len(kp_orig) * 100:.1f}%")
    img1 = cv.drawKeypoints(img, kp_orig, None, color=(255, 0, 0))
    img2 = cv.drawKeypoints(rotated, kp_rot, None, color=(255, 0, 0))
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(img1, cmap='gray')
    plt.title('BRIEF (Original)')
    plt.axis('off')
    plt.subplot(1, 2, 2)
    plt.imshow(img2, cmap='gray')
    plt.title(f'BRIEF (Rotated {ROTATION_ANGLE}\u00b0)')
    plt.axis('off')
    if SAVE_RESULTS:
        plt.savefig(f'{OUTPUT_DIR}/brief_rotation_{image_name}.png',
                    bbox_inches='tight', dpi=150)
    plt.close()


def experiment_rotation_orb(img, image_name):
    orb = cv.ORB_create()
    rotated = apply_rotation(img, ROTATION_ANGLE)
    kp_orig = orb.detect(img, None)
    kp_rot = orb.detect(rotated, None)
    print(f"\n=== ORB Rotation - {image_name} ===")
    print(f"Original: {len(kp_orig)} keypoints")
    print(f"Rotated: {len(kp_rot)} keypoints")
    print(f"Keypoint retention: {len(kp_rot) / len(kp_orig) * 100:.1f}%")
    img1 = cv.drawKeypoints(img, kp_orig, None, color=(0, 255, 0),
                            flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    img2 = cv.drawKeypoints(rotated, kp_rot, None, color=(0, 255, 0),
                            flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(img1, cmap='gray')
    plt.title('ORB (Original)')
    plt.axis('off')
    plt.subplot(1, 2, 2)
    plt.imshow(img2, cmap='gray')
    plt.title(f'ORB (Rotated {ROTATION_ANGLE}\u00b0)')
    plt.axis('off')
    if SAVE_RESULTS:
        plt.savefig(f'{OUTPUT_DIR}/orb_rotation_{image_name}.png',
                    bbox_inches='tight', dpi=150)
    plt.close()


def experiment_rotation_surf(image_path, image_name):
    if not SURF_AVAILABLE:
        print(f"\n=== SURF Rotation - {image_name} ===")
        print("SURF skipped (mahotas not available)")
        return
    f = load_image_for_surf(image_path)
    if f is None:
        return
    h, w = f.shape
    M = cv.getRotationMatrix2D((w / 2, h / 2), ROTATION_ANGLE, 1.0)
    f_rot = cv.warpAffine(f, M, (w, h))
    spoints_orig = surf.surf(f, 4, 6, 2)
    spoints_rot = surf.surf(f_rot, 4, 6, 2)
    print(f"\n=== SURF Rotation - {image_name} ===")
    print(f"Original: {len(spoints_orig)} keypoints")
    print(f"Rotated: {len(spoints_rot)} keypoints")
    print(f"Keypoint retention: {len(spoints_rot) / len(spoints_orig) * 100:.1f}%")
    n = min(100, len(spoints_rot))
    values = np.zeros(n, int)
    colors = np.array([(255, 0, 0)], dtype=np.uint8)
    vis = surf.show_surf(f_rot, spoints_rot[:n], values, colors)
    plt.figure(figsize=(6, 6))
    plt.imshow(vis, cmap='gray')
    plt.title(f'SURF (Rotated {ROTATION_ANGLE}\u00b0)')
    plt.axis('off')
    if SAVE_RESULTS:
        plt.savefig(f'{OUTPUT_DIR}/surf_rotation_{image_name}.png',
                    bbox_inches='tight', dpi=150)
    plt.close()


def experiment_blur_fast(img, image_name):
    fast = cv.FastFeatureDetector_create()
    blurred = apply_blur(img, BLUR_KERNEL)
    kp_orig = fast.detect(img, None)
    kp_blur = fast.detect(blurred, None)
    print(f"\n=== FAST Blur - {image_name} ===")
    print(f"Original: {len(kp_orig)} keypoints")
    print(f"Blurred: {len(kp_blur)} keypoints")
    print(f"Keypoint retention: {len(kp_blur) / len(kp_orig) * 100:.1f}%")
    img1 = cv.drawKeypoints(img, kp_orig, None, color=(255, 0, 0))
    img2 = cv.drawKeypoints(blurred, kp_blur, None, color=(255, 0, 0))
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(img1, cmap='gray')
    plt.title('FAST (Original)')
    plt.axis('off')
    plt.subplot(1, 2, 2)
    plt.imshow(img2, cmap='gray')
    plt.title('FAST (Gaussian Blur)')
    plt.axis('off')
    if SAVE_RESULTS:
        plt.savefig(f'{OUTPUT_DIR}/fast_blur_{image_name}.png',
                    bbox_inches='tight', dpi=150)
    plt.close()


def experiment_blur_brief(img, image_name):
    try:
        fast = cv.FastFeatureDetector_create()
        brief = cv.xfeatures2d.BriefDescriptorExtractor_create()
    except AttributeError:
        print("Warning: BRIEF not available")
        return
    blurred = apply_blur(img, BLUR_KERNEL)
    kp_orig = fast.detect(img, None)
    kp_blur = fast.detect(blurred, None)
    kp_orig, des_orig = brief.compute(img, kp_orig)
    kp_blur, des_blur = brief.compute(blurred, kp_blur)
    print(f"\n=== BRIEF Blur - {image_name} ===")
    print(f"Original: {len(kp_orig)} keypoints")
    print(f"Blurred: {len(kp_blur)} keypoints")
    print(f"Keypoint retention: {len(kp_blur) / len(kp_orig) * 100:.1f}%")
    img1 = cv.drawKeypoints(img, kp_orig, None, color=(255, 0, 0))
    img2 = cv.drawKeypoints(blurred, kp_blur, None, color=(255, 0, 0))
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(img1, cmap='gray')
    plt.title('BRIEF (Original)')
    plt.axis('off')
    plt.subplot(1, 2, 2)
    plt.imshow(img2, cmap='gray')
    plt.title('BRIEF (Gaussian Blur)')
    plt.axis('off')
    if SAVE_RESULTS:
        plt.savefig(f'{OUTPUT_DIR}/brief_blur_{image_name}.png',
                    bbox_inches='tight', dpi=150)
    plt.close()


def experiment_blur_orb(img, image_name):
    orb = cv.ORB_create()
    blurred = apply_blur(img, BLUR_KERNEL)
    kp_orig = orb.detect(img, None)
    kp_blur = orb.detect(blurred, None)
    print(f"\n=== ORB Blur - {image_name} ===")
    print(f"Original: {len(kp_orig)} keypoints")
    print(f"Blurred: {len(kp_blur)} keypoints")
    print(f"Keypoint retention: {len(kp_blur) / len(kp_orig) * 100:.1f}%")
    img1 = cv.drawKeypoints(img, kp_orig, None, color=(0, 255, 0),
                            flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    img2 = cv.drawKeypoints(blurred, kp_blur, None, color=(0, 255, 0),
                            flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(img1, cmap='gray')
    plt.title('ORB (Original)')
    plt.axis('off')
    plt.subplot(1, 2, 2)
    plt.imshow(img2, cmap='gray')
    plt.title('ORB (Gaussian Blur)')
    plt.axis('off')
    if SAVE_RESULTS:
        plt.savefig(f'{OUTPUT_DIR}/orb_blur_{image_name}.png', bbox_inches='tight', dpi=150)
    plt.close()


def experiment_blur_surf(image_path, image_name):
    if not SURF_AVAILABLE:
        print(f"\n=== SURF Blur - {image_name} ===")
        print("SURF skipped (mahotas not available)")
        return
    f = load_image_for_surf(image_path)
    if f is None:
        return
    f_blur = cv.GaussianBlur(f, BLUR_KERNEL, 0)
    spoints_orig = surf.surf(f, 4, 6, 2)
    spoints_blur = surf.surf(f_blur, 4, 6, 2)
    print(f"\n=== SURF Blur - {image_name} ===")
    print(f"Original: {len(spoints_orig)} keypoints")
    print(f"Blurred: {len(spoints_blur)} keypoints")
    print(f"Keypoint retention: {len(spoints_blur) / len(spoints_orig) * 100:.1f}%")
    n = min(100, len(spoints_blur))
    values = np.zeros(n, int)
    colors = np.array([(255, 0, 0)], dtype=np.uint8)
    vis = surf.show_surf(f_blur, spoints_blur[:n], values, colors)
    plt.figure(figsize=(6, 6))
    plt.imshow(vis, cmap='gray')
    plt.title('SURF (Gaussian Blur)')
    plt.axis('off')
    if SAVE_RESULTS:
        plt.savefig(f'{OUTPUT_DIR}/surf_blur_{image_name}.png',
                    bbox_inches='tight', dpi=150)
    plt.close()


def generate_comparison_chart(stats_data):
    if not stats_data:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Feature Detector Comparison (FAST,BRIEF, ORB, SURF)',
                 fontsize=16, fontweight='bold')

    images = list(stats_data.keys())
    detectors = ['FAST', 'BRIEF', 'ORB', 'SURF']

    keypoints_data = {det: [] for det in detectors}
    time_data = {det: [] for det in detectors}

    for img in images:
        for det in detectors:
            if det in stats_data[img] and stats_data[img][det]:
                keypoints_data[det].append(stats_data[img][det]['keypoints'])
                time_data[det].append(stats_data[img][det]['time_ms'])
            else:
                keypoints_data[det].append(0)
                time_data[det].append(0)

    x = np.arange(len(images))
    width = 0.25

    ax1 = axes[0, 0]
    for i, det in enumerate(detectors):
        ax1.bar(x + i * width, keypoints_data[det], width, label=det)
    ax1.set_ylabel('Number of Keypoints')
    ax1.set_title('Keypoints Detected per Image')
    ax1.set_xticks(x + width)
    ax1.set_xticklabels(images)
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)

    ax2 = axes[0, 1]
    for i, det in enumerate(detectors):
        ax2.bar(x + i * width, time_data[det], width, label=det)
    ax2.set_ylabel('Time (ms)')
    ax2.set_title('Detection Time per Image')
    ax2.set_xticks(x + width)
    ax2.set_xticklabels(images)
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    ax3 = axes[1, 0]
    for det in detectors:
        kp_list = [k for k in keypoints_data[det] if k > 0]
        time_list = [t for t in time_data[det] if t > 0]
        if kp_list and time_list:
            kp_avg = np.mean(kp_list)
            time_avg = np.mean(time_list)
            ax3.scatter(time_avg, kp_avg, s=200, label=det, alpha=0.7)
            ax3.text(time_avg, kp_avg, det, ha='center', va='center', fontweight='bold')
    ax3.set_xlabel('Average Detection Time (ms)')
    ax3.set_ylabel('Average Keypoints')
    ax3.set_title('Speed vs Keypoints Trade-off')
    ax3.grid(alpha=0.3)
    ax3.legend()

    ax4 = axes[1, 1]
    ax4.axis('tight')
    ax4.axis('off')
    table_data = []
    for det in detectors:
        kp_list = [k for k in keypoints_data[det] if k > 0]
        time_list = [t for t in time_data[det] if t > 0]
        kp_avg = np.mean(kp_list) if kp_list else 0
        time_avg = np.mean(time_list) if time_list else 0
        table_data.append([det, f'{kp_avg:.0f}', f'{time_avg:.2f}'])
    table = ax4.table(cellText=table_data, colLabels=['Detector', 'Avg Keypoints', 'Avg Time (ms)'], cellLoc='center',
                      loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    ax4.set_title('Average Performance Metrics')
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/comparison_summary_with_surf.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nComparison chart saved: {OUTPUT_DIR}/comparison_summary_with_surf.png")


def save_statistics_csv(stats_data):
    csv_file = f'{OUTPUT_DIR}/experiment_statistics_with_surf.csv'
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Image', 'Detector', 'Keypoints', 'Detection Time (ms)', 'Timestamp'])
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        for image, detectors in stats_data.items():
            for detector, metrics in detectors.items():
                if metrics:
                    writer.writerow(
                        [image, detector, metrics.get('keypoints', 'N/A'), f"{metrics.get('time_ms', 0):.2f}",
                         timestamp])
    print(f"\nStatistics saved: {csv_file}")


def main():
    print("Computer Vision Assignment 1 - Feature Detector Comparison (FAST, BRIEF, ORB, SURF)")
    print("=" * 85)

    if SURF_AVAILABLE:
        print("SURF available via mahotas library")
    else:
        print("SURF not available (install: pip install mahotas imageio)")

    try:
        check_images_exist()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    if SAVE_RESULTS:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        print(f"\nResults will be saved to: {OUTPUT_DIR}/")

    stats_data = {}
    for image_path in IMAGES:
        image_name = os.path.splitext(image_path)[0]
        print(f"\n{'=' * 85}")
        print(f"Processing: {image_path}")
        print(f"{'=' * 85}")
        stats_data[image_name] = {}
        try:
            img = load_image(image_path)
            print("\n--- EXPERIMENT 1: Baseline Feature Detection ---")
            stats_data[image_name]['FAST'] = experiment_fast(img, image_name)
            stats_data[image_name]['BRIEF'] = experiment_brief(img, image_name)
            stats_data[image_name]['ORB'] = experiment_orb(img, image_name)
            stats_data[image_name]['SURF'] = experiment_surf(image_path, image_name)
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            continue

    print(f"\n{'=' * 85}")
    print("EXPERIMENT 2: Rotation Invariance Tests (House.jpg)")
    print(f"{'=' * 85}")
    try:
        img = load_image('House.jpg')
        experiment_rotation_fast(img, 'House')
        experiment_rotation_brief(img, 'House')
        experiment_rotation_orb(img, 'House')
        if SURF_AVAILABLE:
            experiment_rotation_surf('House.jpg', 'House')
    except Exception as e:
        print(f"Error in rotation tests: {e}")

    print(f"\n{'=' * 85}")
    print("EXPERIMENT 3: Blur Robustness Tests (House.jpg)")
    print(f"{'=' * 85}")
    try:
        img = load_image('House.jpg')
        experiment_blur_fast(img, 'House')
        experiment_blur_brief(img, 'House')
        experiment_blur_orb(img, 'House')
        if SURF_AVAILABLE:
            experiment_blur_surf('House.jpg', 'House')
    except Exception as e:
        print(f"Error in blur tests: {e}")

    if SAVE_RESULTS and stats_data:
        save_statistics_csv(stats_data)
        generate_comparison_chart(stats_data)

    print(f"\n{'=' * 85}")
    print("All experiments completed!")
    print(f"{'=' * 85}")

    if SAVE_RESULTS:
        png_count = len([f for f in os.listdir(OUTPUT_DIR) if f.endswith('.png')])
        print(f"\nResults saved in: {OUTPUT_DIR}/")
        print(f" - {png_count} visualizations")
        print(f" - 1 CSV statistics file")
        print(f" - 1 comparison chart")


if __name__ == "__main__":
    main()