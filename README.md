# YOLO Data Training
## TODO
- Histograms for event data streams
- Train/get pre-trained Prophesee Event datasets/models
- Test against test data from Google Drive

## AI Disclosure

Evan: Some usage of AI (mainly Gemini) was used here as I am still understanding how to train data properly. If any issues arise in my methods, please feel free to correct me.

James: Used Codex for most scripting.

## Preface

This is my (very poor) attempt to train data for detecting people in night conditions via multimodal camera systems through the likes of event cameras, thermal cameras, and RGB cameras. Below shows the basic setup of extracting labeled images (usually done in a specified format) into proper YOLO directory structure, which can then be trained for accuracy on detecting people.

## Preliminaries

### Python
Note all Python scripts are run in the repo's root directory.

A Python venv ```label_venv``` has been provided in the repo for my convenience. If you wish to make your own venv with the same name, just run the following:
```
python -m venv label_venv
```
You can then activate it by either Windows:
```
label_venv/Scripts/activate
```
or MacOS/Linux:
```
source label_venv/bin/activate
```

However, your system may differ from mines, so it's recommended to just install all the necessary packages for your specific machine via ```pip``` by running:
```
pip install -r scripts/requirements.txt
```

## Datasets

### tldr dataset setup table
| dataset | setup script | comments |
|------|----------|---|
| Kaggle [`samdazel/teledyne-flir-adas-thermal-dataset-v2`](https://www.kaggle.com/datasets/samdazel/teledyne-flir-adas-thermal-dataset-v2)  | `setup_flir_adas.py` | |
| [Huggingface `prophesee-ai/gen4-automotive-histos`](https://huggingface.co/datasets/prophesee-ai/gen4-automotive-histos) | `setup_event.py` | |
| halloween data[Tomas' shared drive folder "Labeled Data"](https://drive.google.com/drive/u/0/folders/1y9bPPfOj5VZPSKxZStzcLZLWovullrKq) | `setup_tomaproj.py` | Needs manual download from the link, then extract into folder named tomaproj_labeled |
| Self-labeled format or [Tomas' shared drive folder "Data_to_Label"](https://drive.google.com/drive/u/0/folders/1G72LEmLNAbJNl22bNCU49C95-f9fJH03) | `prepare_jpg_dataset.py` | Needs to be in folder named original_data |

### Personal dataset
The datasets are not provided due to storage limits on Github. The dataset I labeled will be on a Google Drive (TBD) whereas the other reference datasets can be downloaded by scripts provided.

If the self-made datasets are obtained, they will be in the format within ```original_data```:
```
Event_Data/
  {data_date}/                  Dates data was taken
    {images}/                   Images taken within said date
RGB_Data/
  ...
Thermal_Image_Data/
  ...

Labels_Event/
    {labels_date}/                  Dates labels are referencing
    {images}/                   .txt labels taken within said date
Labels_RGB/
    ...
Labels_Event
    ...
```
Note that there could be multiple dates for data and their corresponding labels.

To prep these for YOLO training, it has to be converted into the following format (found in ```datasets```):
```
yolo_jpg_dataset/
    images/
        train/
            ...
        val/
            ...
    labels/
        train/
            ...
        val/
            ...
    data.yaml
```

This is abstracted by ```prepare_jpg_dataset.py```, which will ask which folder to convert to YOLO-ready form. By default (if not specified) it pull from ```original_data```. Just run:
```
python scripts/prepare_jpg_dataset.py [-h] [--data-root DATA_ROOT] [--dates DATES [DATES ...]] [--out-dir OUT_DIR]
```
No argument flags entered will just have the program ask you for the directories instead. Change ```python``` to ```python3``` on Linux/MacOS if necessary.

The resulting directory structure is saved in ```datasets/yolo_jpg_dataset``` by default.

The script also creates per-modality YAML files & validation file pointers. They are stored within ```configs```.

### FLIR
A FLIR pre-trained dataset is used that can be added into the results. Evidently, like the personal dataset, the Github has no files but has the directory listed in ```datasets/flir_adas_v2``` for you to download with the provided scripts.

The dataset for this example is provided by ```samdazel/teledyne-flir-adas-thermal-dataset-v2```. More info on it can be found [here](https://www.kaggle.com/datasets/samdazel/teledyne-flir-adas-thermal-dataset-v2).

To add the dataset, just run the following python script:
```
python scripts/setup_flir_adas.py
```

### Event
DSEC provides public event camera sequences and object detection labels. For this example, we use the night sequence `zurich_city_09_a`. More info [here](https://dsec.ifi.uzh.ch/dsec-datasets/download/).

Like FLIR, the formatted dataset is output to `datasets/dsec_event_dataset` and can be downloaded, extracted, and rendered into YOLO-formatted event frames via:
```
python -u scripts/setup_event.py
```

## Training
Because `yolo26s.pt` is pretrained on standard RGB images (COCO), training on event data follows a **two-stage transfer learning workflow**:
1. **Stage 1 (Domain Adaptation):** Train `models/yolo26s.pt` on the public DSEC event dataset (`datasets/dsec_event_dataset`) so the backbone learns event-camera edges and polarity features.
2. **Stage 2 (Fine-Tuning):** Take the resulting `best.pt` checkpoint and fine-tune it on your own custom dataset (`datasets/tomaproj_events`, `datasets/yolo_jpg_dataset`, etc.).

The model utilized is YOLOv26s. Below are the scripts, commands, and flag breakdowns used for each stage.

### Stage 1: Pre-Train on DSEC Event Data
To adapt the base `models/yolo26s.pt` weights to event frames, run `scripts/train_yolo26.py`:
```
python scripts/train_yolo26.py dsec_event_dataset
```
Or run the equivalent:
```
yolo detect train data=datasets/dsec_event_dataset/data.yaml model=models/yolo26s.pt epochs=100 imgsz=640 batch=0.80 device=0 workers=0 cache=ram hsv_h=0.0 hsv_s=0.0 project=runs/detect name=event-pretrain exist_ok=True
```
Note: `hsv_h=0.0` and `hsv_s=0.0` disable hue and saturation augmentations so event polarity colors/grayscale intensities are preserved.

### Stage 2: Fine-Tune on Your Custom Dataset
Once Stage 1 finishes, pass its `best.pt` weights into `scripts/train_from_pretrained.py` to fine-tune on your own collected data:
```
python scripts/train_from_pretrained.py runs/detect/<STAGE_1_RUN>/weights/best.pt tomaproj_events
```
Or run the equivalent CLI command directly (using `datasets/yolo_jpg_dataset/data.yaml` or `datasets/tomaproj_events/data.yaml`):
```
yolo detect train data=datasets/yolo_jpg_dataset/data.yaml model=runs/detect/event-pretrain/weights/best.pt epochs=100 imgsz=640 batch=0.80 device=0 workers=0 cache=ram hsv_h=0.0 hsv_s=0.0 project=runs/detect name=v2-train exist_ok=True
```
Flag Breakdown:
- `yolo detect train` invokes the detection task (bounding boxes) and training mode (updates weights).
- `data=.../data.yaml` points YOLO to the dataset configuration. Change this if the directory with the organized files is stored elsewhere.
- `model=...` specifies the starting model weights (models/yolo26s.pt for Stage 1, or the Stage 1 best.pt checkpoint for Stage 2).
- `epochs=100` sets maximum complete passes through the training dataset. patience=100 can also be used to stop early if validation accuracy doesn't improve within 100 passes.
- `imgsz=640` resizes all images to 640x640 squares to introduce uniform resolution.
- `batch=0.80` sets the batch size to 80% of your GPU's VRAM capacity (which, on an RTX 3060 Ti, is 80% of 8GB).
- `device=0` forces training on GPU index 0 (the dedicated GPU). Change as needed.
- `workers=0` sets background PyTorch data-loader processes to 0 to avoid Windows multiprocessing issues.
- `cache=ram` preloads the .jpg data into RAM for quicker processing as opposed to pulling directly from storage.
- `hsv_h=0.0 hsv_s=0.0` disables color-shifting augmentations so event polarity encoding remains intact.
- `project=runs/detect` sets the root output folder to runs/detect.
- `name=v2-train` sets the name of the trained run folder within runs/detect.
- `exist_ok=True` allows YOLO to overwrite/reuse an existing trained folder with the same name. If False, YOLO increments the folder name (e.g., v2-train2).

### Validation & Testing
Once training completes, evaluate the model against your held-out `val` split (avoid evaluating on `train` splits after fine-tuning to prevent data leakage):
```
yolo detect val model=runs/detect/v2-train/weights/best.pt data=datasets/yolo_jpg_dataset/data.yaml split=val device=0 workers=0 project=runs/detect name=v2-val exist_ok=True
```
Flag Breakdown:
- `yolo detect val` runs validation mode: a single pass over the held-out dataset to compute precision, recall, mAP50, mAP50-95, and the confusion matrix.
- `model=runs/detect/v2-train/weights/best.pt` specifies the checkpoint to evaluate.
- `data=datasets/yolo_jpg_dataset/data.yaml` points to the dataset YAML containing the val split.
- `split=val` explicitly evaluates only on the validation split.
All remaining flags match the training breakdown above.

To validate per modality (`thermal`, `event`, or `rgb`):
```
yolo detect val model=runs/detect/v2-train/weights/best.pt data=configs/thermal.yaml split=val device=0 workers=0 project=runs/detect name=v2-thermal-val exist_ok=True
```
- `data=configs/thermal.yaml` specifies the modality config to validate against (swap with `configs/event.yaml` or `configs/rgb.yaml` as needed).

To run visual inference and save annotated bounding-box images on a folder of raw pictures:
```
yolo detect predict model=runs/detect/v2-train/weights/best.pt source=datasets/tomaproj_events/images/val imgsz=640 conf=0.25 device=0 save=True project=runs/detect name=v2-pred-event exist_ok=True
```