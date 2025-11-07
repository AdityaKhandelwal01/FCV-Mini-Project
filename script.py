import cv2
import pytesseract
from ultralytics import YOLO
import psutil
import time
import tracemalloc
import os
from threading import Thread
#Test Images/Datacluster_number_plates (89).jpg
#
# === CONFIGURATION ===
MODEL_PATH = "license_plate_detector.pt"
IMAGE_PATH = "Demo/test4.jpg"
CONFIDENCE_THRESHOLD = 0.3
YOLO_INPUT_SIZE = 640
MARGIN = 10
UPSCALE_FACTOR = 2

# === TESSERACT CONFIGURATION ===
pytesseract.pytesseract.tesseract_cmd = "C:/Users/Aditya/AppData/Local/Programs/Tesseract-OCR/tesseract.exe"
OCR_CONFIG = "--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

# === MONITORING FUNCTIONS ===
def monitor_resources(interval=0.1):
    process = psutil.Process(os.getpid())
    while monitor_resources.running:
        cpu = process.cpu_percent(interval=None)
        mem = process.memory_info().rss / (1024 ** 2)  # MB
        print(f"[MONITOR] CPU: {cpu:.2f}% | RAM: {mem:.2f} MB")
        time.sleep(interval)

def run_with_monitoring(target_func, *args, **kwargs):
    tracemalloc.start()
    monitor_resources.running = True
    monitor_thread = Thread(target=monitor_resources)
    monitor_thread.start()

    start_time = time.time()
    result = target_func(*args, **kwargs)
    end_time = time.time()

    monitor_resources.running = False
    monitor_thread.join()

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"\n--- Execution Summary ---")
    print(f"Execution Time: {end_time - start_time:.2f} seconds")
    print(f"Peak Memory Usage: {peak / (1024 ** 2):.2f} MB")

    return result

# === HELPER FUNCTION ===
def expand_box(x1, y1, x2, y2, img_w, img_h, margin=10):
    x1 = max(0, x1 - margin)
    y1 = max(0, y1 - margin)
    x2 = min(img_w - 1, x2 + margin)
    y2 = min(img_h - 1, y2 + margin)
    return x1, y1, x2, y2

# === MAIN FUNCTION ===
def main():
    model = YOLO(MODEL_PATH)

    original_image = cv2.imread(IMAGE_PATH)
    if original_image is None:
        print(f"[ERROR] Could not read image: {IMAGE_PATH}")
        return

    resized_image = cv2.resize(original_image, (YOLO_INPUT_SIZE, YOLO_INPUT_SIZE))
    results = model(resized_image, verbose=False)

    for box in results[0].boxes:
        conf = float(box.conf)
        if conf < CONFIDENCE_THRESHOLD:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        img_h, img_w = resized_image.shape[:2]
        x1, y1, x2, y2 = expand_box(x1, y1, x2, y2, img_w, img_h, MARGIN)

        cv2.rectangle(resized_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        plate_crop = resized_image[y1:y2, x1:x2]
        if plate_crop.size == 0:
            print("[WARNING] Empty crop, skipping.")
            continue

        # Upscale and preprocess
        plate_crop = cv2.resize(plate_crop, None, fx=UPSCALE_FACTOR, fy=UPSCALE_FACTOR, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # OCR attempt 1: thresholded image
        plate_text = pytesseract.image_to_string(thresh, config=OCR_CONFIG).strip().replace(" ", "").replace("\n", "")

        # OCR attempt 2: raw image
        if not plate_text:
            plate_text = pytesseract.image_to_string(plate_crop, config=OCR_CONFIG).strip().replace(" ", "").replace("\n", "")

        if plate_text:
            print(f"[OCR] Plate: {plate_text}")
            cv2.putText(resized_image, plate_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            print("[INFO] OCR failed for one box.")

    # Show final result
    cv2.imshow("Number Plate Recognition", resized_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# === RUN WITH MONITORING ===
if __name__ == "__main__":
    run_with_monitoring(main)
