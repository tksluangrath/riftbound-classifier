# Riftbound Card Classifier

Identify a Riftbound TCG card from a photo. You give it an image and it returns the five most likely card names, ranked.

![Demo](docs/demo.gif)

## How it works

There are three modes in `model.py`:

- **embed** (default): embeds the image with a pretrained ResNet18 and finds the closest canonical card images. No training.
- **finetune**: a ResNet18 with a trained final layer.
- **ocr_fusion**: reads the card name with EasyOCR and mixes a fuzzy name match into the embed score.

The embed mode works best. The fine-tuned head scored near chance, and OCR fusion hurt accuracy on cards that have a real photo. The details are in [docs/writeup.pdf](docs/writeup.pdf).

## Results

From the write-up, which used an earlier set of 35 cards (49 images). Top-1 accuracy:

- Embed: 92.6% on augmented reference images, 71.4% on 14 real photos.
- Fine-tuned head: 5.1% and 0.0%.
- OCR fusion, on augmented images: helped cards with no real photo (92.4% to 95.2%) but hurt cards with one (92.9% to 51.4%). On the 14 real photos it went from 71.4% to 78.6%, too few to tell.

The sample is small, so treat these as rough.

## Project layout

```
model.py          Classifier and smoke tests
evaluate.py       Stats helpers (Wilson CI, bootstrap, McNemar, macro F1) and the write-up report
app.py            Streamlit demo
scripts/scrape.py Downloads card images and updates data/manifest.csv
tests/            pytest checks for the manifest
data/             Card images and manifest.csv
docs/             Write-up, demo gif, figures
```

## Setup

You need Python 3.10 or newer. Use a virtual environment, since PyTorch and EasyOCR are large.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads the ImageNet ResNet18 weights, so it needs internet once.

## Usage

Run the embed smoke test. It classifies augmented copies of the card images:

```bash
python3 model.py --mode embed
```

Train the fine-tuned head (saves `model.pt`):

```bash
python3 model.py --mode finetune --time-budget-sec 900
```

Classify an image from Python:

```python
from model import predict_topk
predict_topk("data/images/card_001_ahri-alluring_photo1.jpg", k=5)
# mode can be "embed", "finetune", or "ocr_fusion"
```

Run the demo and upload a photo or use your camera:

```bash
streamlit run app.py
```

It runs at http://localhost:8501.

Re-download card images (cards already in the manifest are skipped):

```bash
python3 scripts/scrape.py
```

## Tests

```bash
python3 -m pytest tests/
python3 evaluate.py
```

- `tests/test_pipeline.py` checks the manifest: no duplicate ids, no empty names or paths, every image exists, and no card is in both the canonical (train) and photo (test) sets.
- `evaluate.py` runs the stats helpers on fake labels. It does not load the model.

## Data sources

- Card images from the [tcgodds.com](https://tcgodds.com/riftbound/origins/cards/) Origins checklist.
- Real photos from marketplace and r/RiftboundTCGTRADES listings.

## License

MIT. See [LICENSE](LICENSE).
