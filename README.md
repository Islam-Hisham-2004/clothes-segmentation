# Clothes Segmentation

Clothing detection and instance segmentation project using
**YOLO26s-seg** trained on a filtered Fashionpedia dataset.

The model supports 9 clothing classes: `top`, `jacket`, `pants`,
`shorts`, `skirt`, `coat`, `dress`, `shoe`, `bag`.

## Setup

Clone the repository and enter the project directory:

``` bash
git clone https://github.com/Islam-Hisham-2004/clothes-segmentation.git
cd "clothes segmentation"
```

Create and activate a virtual environment:

``` bash
python -m venv .venv
```

Windows PowerShell:

``` powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

``` bash
pip install -r requirements.txt
```

## Run the Code

The trained model is included at `models/best.pt`.

Run inference on an image:

``` bash
python scripts/inference.py --source "test-images/man.png"
```

Results are saved under `outputs/inference/`.

For camera inference:

``` bash
python scripts/camera_inference.py
```

## Reproduce Results

The training notebook is available at:

`notebooks/yolo-clothes-segmentation.ipynb`

The training configuration is stored at:

`configs/yolo26s_training_args.yaml`

Training and evaluation artifacts used in the report are included in:

-   `outputs/training/`
-   `outputs/evaluation/`
-   `outputs/validation_samples/`

The final report is available in the `docs/` directory.
