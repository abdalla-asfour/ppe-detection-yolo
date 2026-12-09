
# PPE Detection with Fine-tuned YOLO11n

Object detection app (Streamlit) using YOLO11n fine-tuned on the Ultralytics Construction-PPE dataset.

## Run locally
```bash
pip install -r requirements.txt
# put your fine-tuned weights next to app.py as best.pt
streamlit run app.py
```

## Files
- `app.py` – Streamlit application (loads `best.pt`)
- `requirements.txt` – dependencies
- `best.pt` – fine-tuned weights (or set env var `HF_MODEL_REPO` to load from the Hugging Face Hub)
- `YOLO_PPE_Lab.ipynb` – dataset exploration, fine-tuning and evaluation

## Credits
- Dataset: Ultralytics Construction-PPE (CC BY 4.0) – https://docs.ultralytics.com/datasets/detect/construction-ppe/
- Pretrained model: YOLO11n (Ultralytics) – https://docs.ultralytics.com/models/yolo11/
- Libraries: Ultralytics, PyTorch, Streamlit, OpenCV
