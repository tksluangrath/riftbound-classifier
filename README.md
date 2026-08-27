---
noteId: "4e082160a23811f1a74c7b7f11dd6f9f"
tags: []

---

# Riftbound Card Classifier

Identify a Riftbound TCG card from a photo. Give it a card image, get back the
five most likely card names, ranked.

The default mode is a nearest-neighbor search over ResNet18 embeddings of the
canonical card art, with no training involved. There's also a fine-tuned
classifier head and an OCR-fusion mode. Neither beat the plain embedding
baseline on real photos; `writeup.pdf` has the numbers.

## Getting started

Local setup for development. There's no hosted version. The demo runs on your
machine through Streamlit.

### Prerequisites

Python 3.10 or newer and pip. PyTorch, timm, and EasyOCR together pull a few
hundred MB, so use a virtualenv:

```
python3 -m venv .venv && source .venv/bin/activate
```

### Installing

Install the dependencies:

```
pip install -r requirements.txt
```

Build the index and run the embedding smoke test. The first run downloads the
ImageNet ResNet18 weights, so it needs network access once:

```
python3 model.py --mode embed
```

You should see augmented copies of the canonical images classified back
against the canonical index:

```
[embed] building nearest-neighbor index from 75 canonical images...
[embed] top-5 smoke-test accuracy: 1.000 (75/75)
```

To classify an image from Python:

```
>>> from model import predict_topk
>>> predict_topk("data/images/card_001_ahri-alluring_photo1.jpg", k=5)
[('Ahri, Alluring', 0.93), ('Malzahar, Fanatic', 0.71), ...]
```

Or run the demo and upload a photo:

```
streamlit run app.py
```

## Running the tests

```
python3 -m pytest test_pipeline.py
```

### Manifest and leakage checks

`test_pipeline.py` checks the dataset manifest that every other script reads:
no duplicate `card_id`, no null `name` or `local_path`, every referenced image
actually on disk, and no `card_id` shared between the `canonical` split (train
candidates) and the `photo` split (the real test set). That split check is the
one that matters. A leak there would quietly inflate every accuracy number.

### Stats helpers

Running `evaluate.py` on its own exercises the Wilson CI, bootstrap CI,
McNemar, and confusion/macro-F1 helpers against synthetic labels. It never
touches the model, so it catches breakage in the stats code by itself.

```
python3 evaluate.py
```

## Deployment

None. To show the demo to someone, run `streamlit run app.py` anywhere the
dependencies are installed. It listens on port 8501.

## Built With

* [PyTorch](https://pytorch.org/), model and training loop
* [timm](https://github.com/huggingface/pytorch-image-models), ResNet18 backbone, ImageNet-pretrained
* [Albumentations](https://albumentations.ai/), augmentation that fakes a phone photo: perspective, glare, blur, occlusion
* [EasyOCR](https://github.com/JaidedAI/EasyOCR) and [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz), the optional OCR-fusion mode
* [scikit-learn](https://scikit-learn.org/) and [SciPy](https://scipy.org/), evaluation statistics
* [Streamlit](https://streamlit.io/), demo UI

## Versioning

No release tags yet. History lives on `main`.

## Authors

Terrance Luangrath ([tksluangrath](https://github.com/tksluangrath))

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgments

* Canonical card images scraped from [tcgodds.com](https://tcgodds.com/riftbound/origins/cards/)'s Origins checklist
* Real card photos from marketplace and r/RiftboundTCGTRADES listings
* Method, negative results, and confidence intervals: `writeup.pdf`
