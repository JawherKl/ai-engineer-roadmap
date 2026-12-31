# Image Classifier — PyTorch CNN

This project entrypoint corresponds to the Month 3 roadmap deliverable: a custom PyTorch image classifier with training/validation curves, a test report and an inference checkpoint. The canonical model/training implementation lives in `03-cnns-vision/` so the lesson and portfolio project do not drift into duplicate copies.

From the Month 3 directory run:

```bash
python mini-project/image_classifier_pytorch/run.py --epochs 12 --device auto
```

The script trains `DigitCNN` on scikit-learn's bundled handwritten digits dataset and writes artifacts to `03-cnns-vision/outputs/`. Dataset and model limitations are documented in `03-cnns-vision/notes.md`.
