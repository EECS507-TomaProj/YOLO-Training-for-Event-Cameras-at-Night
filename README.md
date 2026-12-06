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
pip install -r python_scripts/requirements.txt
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
python python_scripts/prepare_jpg_dataset.py [-h] [--data-root DATA_ROOT] [--dates DATES [DATES ...]] [--out-dir OUT_DIR]
```
No argument flags entered will just have the program ask you for the directories instead. Change ```python``` to ```python3``` on Linux/MacOS if necessary.

The resulting directory structure is saved in ```datasets/yolo_jpg_dataset``` by default.

The script also creates per-modality YAML files & validation file pointers. They are stored within ```configs```.

### FLIR
A FLIR pre-trained dataset is used that can be added into the results. Evidently, like the personal dataset, the Github has no files but has the directory listed in ```datasets/flir_adas_v2``` for you to download with the provided scripts.

The dataset for this example is provided by ```samdazel/teledyne-flir-adas-thermal-dataset-v2```. More info on it can be found [here](https://www.kaggle.com/datasets/samdazel/teledyne-flir-adas-thermal-dataset-v2).

To add the dataset, just run the following python script:
```
python python_scripts/setup_flir_adas.py
```

### Event
Prophesee provides pre-trained datasets for event cameras. For this example, we use ```prophesee-ai/gen4-automotive-histos```, which mainly focuses on cars but also has people involved. More info [here](https://huggingface.co/datasets/prophesee-ai/gen4-automotive-histos).

Like FLIR, the directory is listed in ```datasets/prophesee_hf_event``` and can be downloaded via the following:
```
python python_scripts/setup_event.py
```

## Training
Since FLIR and Event are pre-trained data, this section will focus on training data from myself.

The model utilized is YOLOv26s. There is good documentation on how the command and their flags work, but for the sake of simplicity, the commands I use will have accompanying explanations.

To train the organized dataset, run either the script `scripts/train_yolo26.py` or the command:
```
yolo detect train data=datasets/yolo_jpg_dataset/data.yaml model=models/yolo26s.pt epochs=100 imgsz=640 batch=0.80 device=0 workers=0 cache=ram project=runs/detect name=v2-train exist_ok=True
```
Breakdown:
- ```yolo detect train``` invokes the detection task (bounding boxes) and training mode (updates weights).
- ```data=datasets/yolo_jpg_dataset/data.yaml``` points YOLO to the dataset we just configured. Change this if the directory with the organized files are stored elsewhere; this is based off the default.
- ```model=models/yolo26s.pt``` specifies the starting model weights, stored within ```models```. Essentially, this gives the model a base to train off of rather then through scratch.
- ```epochs=100``` sets maximum complete passes through the training dataset. ```patience=100``` can also be used to stop early of validation accuracy doesn't improve within 100 passes.
- ```imgsz=640``` resizes all images to 640x640 squares to introduce uniform resolution.
- ```batch=0.80``` sets the batch size to 80% of your GPU's VRAM capacity (which, in my case of the 3060Ti, is 80% of 8GB).
- ```device=0``` forces on GPU index 0, which (usually) is the dedicated GPU. Change as you see fit.
- ```workers=0``` sets background PyTorch processes to 0 (some debugging issue led to this). This can be removed/improved if performance is an issue.
- ```cache=ram``` preloads the ```.jpg``` data into RAM for quicker processing as opposed to pulling directly from storage.
- ```project=runs/detect``` sets the output folder into ```runs/detect```.
- ```name=v2-train``` sets the name of the trained data folder within ```runs/detect```. Can be changed to your liking.
- ```exist_ok=True``` Allows YOLO to overwrite/reuse an existing trained model with the same name. If ```False```, YOLO will increment the folder name by a number on the back; i.e. ```v2-train2```.

Once done, the trained model can be validated with the following:
```
yolo detect val model=runs/detect/v2-train/weights/best.pt data=datasets/yolo_jpg_dataset/data.yaml device=0 workers=0 project=runs/detect name=v2-val exist_ok=True
```
Breakdown:
- ```yolo detect val``` runs validation mode. Single-pass over your trained data to validate precision, revall, mAP50, mAP50-95, and the confusion matrix.
- ```model=runs/detect/v2-train/weights/best.pt``` specifies the best model the validate over (in this case your just-trained model). Change the directory if necessary.
- ```data=datasets/yolo_jpg_dataset/data.yaml``` validates the model against the full untrained training dataset. Change the directory if necessary.
- All other commands after are same as above.

To validate per modality:
```
yolo detect val model=runs/detect/v2-train/weights/best.pt data=configs/thermal.yaml device=0 workers=0 project=runs/detect name=v2-thermal-val exist_ok=True
```
Breakdown:
- ```data=configs/thermal.yaml``` specifies the modality to validate against. This can be changed to event or RGB.
- All other commands are same as above.