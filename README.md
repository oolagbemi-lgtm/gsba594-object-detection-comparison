# Comparing Deep Learning Object Detectors on Real-World Images

GSBA 594 (AI & Machine Learning in Business Analytics) take-home assignment, University of San Diego.
Author: Olumayokun (Mayo) Olagbemi

This project runs three pre-trained computer-vision models on the same set of 12 online images, compares them on
**inference time**, **objects detected** and **confidence (probability)**, and then extracts five additional
features from the images with and without deep learning.

Everything is in one notebook, [`object_detection_comparison.ipynb`](object_detection_comparison.ipynb), which is
saved **with all printed outputs** so it can be read on GitHub without running it. Charts are regenerated when you run it.

## Models compared

| Model | Type | Parameters | Trained on |
|---|---|---|---|
| **YOLOv8n** | One-stage CNN detector (Ultralytics, 2023) | 3.2 M | COCO, 80 classes |
| **YOLO11n** | One-stage CNN detector with attention blocks (Ultralytics, 2024) | 2.6 M | COCO, 80 classes |
| **RT-DETR-L** | Transformer detector, DETR family, no NMS (Baidu, 2023) | 33.0 M | COCO, 80 classes |

## Results (12 images, CPU, 2 cores, confidence threshold 0.25)

| Metric | YOLOv8n | YOLO11n | RT-DETR-L |
|---|---|---|---|
| Avg. inference time per image | 82 ms | **76 ms** | 978 ms |
| Images per second | 12.2 | **13.2** | 1.0 |
| Total objects detected | 57 | 55 | **107** |
| Avg. objects per image | 4.8 | 4.6 | **8.9** |
| Avg. confidence (mean of per-image means) | 0.714 | **0.745** | 0.719 |
| Median confidence of all detections | 0.648 | **0.736** | 0.649 |
| Share of detections with confidence ≥ 0.80 | 40% | **46%** | 36% |
| Unique classes found | 14 | 13 | **21** |

**Takeaways.** YOLO11n was the fastest and the most confident model, about 13x faster than RT-DETR-L on a CPU.
RT-DETR-L found nearly twice as many objects (small birds, background crowd, chairs, a parking meter) and was the most
confident on clear single subjects (eagle 0.96, giraffe 0.97), but it also produced more low-confidence and
false-positive boxes (e.g. a "cat" and four "dogs" in an image with two beagles). YOLOv8n labelled the seven birds in
`home.jpg` as "kite", a misclassification the other two models avoided.

Full per-image results are printed in the notebook and saved to `outputs/per_image_results.csv`.

## Extra features extracted (Part A-ii)

| Feature | Method | Deep learning? | Business use |
|---|---|---|---|
| Fine-grained scene label | YOLO11n-cls (ImageNet, 1,000 classes) | Yes | Adds detail COCO lacks: "bald_eagle", "beagle", "minibus" instead of "bird", "dog", "bus" (product tagging, search) |
| Human pose, 17 keypoints | YOLO11n-pose | Yes | Counts people and body posture (retail footfall, sports analytics, workplace ergonomics/safety) |
| Faces | Haar cascade (Viola-Jones) | No | Fast, lightweight face counting for privacy blurring or audience measurement |
| Dominant colours | K-means on pixels | No | Brand/colour consistency, fashion and product catalogue search |
| Brightness, contrast, sharpness, colourfulness | Pixel statistics, Laplacian variance | No | Automatic image-quality screening before images go into a model or a listing |

The notebook also correlates the quality metrics with each detector's confidence (sharpness had the strongest
positive link with RT-DETR-L confidence, r = 0.40; with only 12 images this is indicative, not conclusive).

## How to run it

### 1. Install

Python 3.9+ is recommended. A GPU is not needed.

```bash
git clone https://github.com/oolagbemi-lgtm/gsba594-object-detection-comparison.git
cd gsba594-object-detection-comparison
pip install -r requirements.txt
```

Model weights (`yolov8n.pt`, `yolo11n.pt`, `rtdetr-l.pt`, `yolo11n-cls.pt`, `yolo11n-pose.pt`) download
automatically from the Ultralytics GitHub releases the first time the notebook runs (about 80 MB in total).

### 2. Add images

Images are **not** included in this repository. Create a folder called `images/` next to the notebook and put your
images in it.

**What kind of images to use**

- **How many:** at least **10**; 10 to 20 keeps the run under about a minute per model on a laptop CPU.
- **Format:** `.jpg`, `.jpeg` or `.png`. Any size works (each model resizes to 640 px), but 500 to 1,500 px wide is ideal.
- **Content:** everyday scenes that contain objects from the **80 COCO classes** the models know: people, cars,
  buses, bicycles, dogs, cats, horses, birds, sports balls, chairs, bottles, laptops and so on.
  Objects outside COCO (e.g. specific fruits or machinery) will simply not be detected.
- **Mix it up for a fair comparison:** include single-subject photos, crowded scenes, small or distant objects,
  people (needed for the pose and face features), at least one grayscale or low-light photo, and a colourful scene.
- Use images you are allowed to use (public sample datasets, Creative Commons, or your own photos).

**Images used for the results above** (all from public sample-image folders on GitHub):

| File | Source |
|---|---|
| dog.jpg, horses.jpg, person.jpg, eagle.jpg, giraffe.jpg, kite.jpg | https://github.com/pjreddie/darknet/tree/master/data |
| beagles.jpg (`image1.jpg`) | https://github.com/tensorflow/models/tree/master/research/object_detection/test_images |
| messi5.jpg, basketball.png (`basketball2.png`), home.jpg | https://github.com/opencv/opencv/tree/4.x/samples/data |
| bus.jpg, zidane.jpg | https://github.com/ultralytics/yolov5/tree/master/data/images |

To download the same set in one go (macOS/Linux):

```bash
mkdir -p images && cd images
D=https://raw.githubusercontent.com/pjreddie/darknet/master/data
for f in dog horses person eagle giraffe kite; do curl -sLO $D/$f.jpg; done
curl -sL -o beagles.jpg https://raw.githubusercontent.com/tensorflow/models/master/research/object_detection/test_images/image1.jpg
O=https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data
curl -sLO $O/messi5.jpg; curl -sLO $O/home.jpg; curl -sL -o basketball.png $O/basketball2.png
Y=https://raw.githubusercontent.com/ultralytics/yolov5/master/data/images
curl -sLO $Y/bus.jpg; curl -sLO $Y/zidane.jpg
cd ..
```

### 3. Run

```bash
jupyter notebook object_detection_comparison.ipynb      # then Run All
# or, headless:
jupyter nbconvert --to notebook --execute --inplace object_detection_comparison.ipynb
```

Settings you may want to change are at the top of the notebook: `IMAGE_DIR`, `CONF_THRES` (default 0.25) and
`IMG_SIZE` (default 640). Timings depend on your hardware; the relative ranking of the models is what matters.

## Outputs

Written to `outputs/` when the notebook runs:

| File | Contents |
|---|---|
| `per_image_results.csv` | One row per model and image: time, object count, mean/max confidence, objects found |
| `all_detections.csv` | Every individual detection: model, image, class, confidence |
| `summary.csv` | The model comparison table above |
| `extra_features.csv` | Part A-ii features per image |
| `comparison_charts.png`, `extra_features.png` | Charts (created when the notebook runs; not committed) |
| `<model>_<image>.jpg` | Annotated images with bounding boxes (not committed) |

## Repository structure

```
├── object_detection_comparison.ipynb   # all code, comments and printed outputs
├── requirements.txt
├── README.md
├── outputs/                            # CSV results from the run above
└── images/                             # put your images here (not committed)
```

## Method notes

- Each model gets one warm-up pass, then each image is timed 3 times with `time.perf_counter()` and the median is kept.
- Only detections with confidence ≥ 0.25 are counted, for all models.
- Run environment for the reported numbers: Python 3.13, PyTorch 2.15 (CPU), Ultralytics 8.4, OpenCV 5.0, 2 CPU cores.

## Acknowledgments

Pre-trained models from [Ultralytics](https://github.com/ultralytics/ultralytics). Haar cascade from
[OpenCV](https://github.com/opencv/opencv). Sample images from the Darknet, TensorFlow Models, OpenCV and YOLOv5
repositories listed above.
