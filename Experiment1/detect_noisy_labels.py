"""Rank noisy annotations with CLIP and optionally verify against ImageNet synsets."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch.nn.functional import normalize
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast


ROOT = Path(__file__).resolve().parent
MODEL = "openai/clip-vit-base-patch32"
PROMPTS = ("a photo of a {}.", "a close-up photo of a {}.", "a photo of the {}.")
DISPLAY_NAMES = {
    "amphibian, amphibious vehicle": "amphibious vehicle",
    "Angora, Angora rabbit": "Angora rabbit",
    "clumber, clumber spaniel": "clumber spaniel",
    "Madagascar cat, ring-tailed lemur, Lemur catta": "ring-tailed lemur",
    "notebook, notebook computer": "notebook computer",
    "organ, pipe organ": "pipe organ",
    "patas, hussar monkey, Erythrocebus patas": "patas monkey",
    "pickup, pickup truck": "pickup truck",
    "scale, weighing machine": "weighing scale",
    "sax, saxophone": "saxophone",
    "switch, electric switch, electrical switch": "electrical switch",
    "swing": "playground swing",
}


def encode_scores(rows, labels, model_path, device, batch_size):
    model = CLIPModel.from_pretrained(model_path).eval().to(device)
    tokenizer = CLIPTokenizerFast.from_pretrained(model_path)
    processor = CLIPImageProcessor(size={"shortest_edge": 224}, crop_size=224)
    prompts = [
        template.format(DISPLAY_NAMES.get(label, label.split(",", 1)[0]))
        for label in labels
        for template in PROMPTS
    ]

    with torch.inference_mode():
        text_embeddings = []
        for start in range(0, len(prompts), batch_size):
            inputs = tokenizer(prompts[start:start + batch_size], padding=True, return_tensors="pt")
            outputs = model.text_model(**inputs.to(device))
            text_embeddings.append(normalize(model.text_projection(outputs.pooler_output)))
        text_features = torch.cat(text_embeddings).reshape(len(labels), len(PROMPTS), -1)
        text_features = normalize(text_features.mean(dim=1))

        image_embeddings = []
        for start in range(0, len(rows), batch_size):
            images = []
            for row in rows[start:start + batch_size]:
                with Image.open(ROOT / "Experiment1_Image" / row["filename"]) as image:
                    images.append(ImageOps.exif_transpose(image).convert("RGB"))
            inputs = processor(images=images, return_tensors="pt").to(device)
            outputs = model.vision_model(pixel_values=inputs.pixel_values)
            image_embeddings.append(normalize(model.visual_projection(outputs.pooler_output)))
            print(f"Encoded {min(start + batch_size, len(rows))}/{len(rows)} images", flush=True)
        image_features = torch.cat(image_embeddings)

    return (image_features @ text_features.T).cpu(), (image_features @ image_features.T).cpu()


def image_support(similarity, annotated, class_count):
    """Average similarities to the two nearest other images with each annotation."""
    similarity.fill_diagonal_(float("nan"))
    support = []
    for class_index in range(class_count):
        peers = similarity[:, annotated == class_index]
        nearest = peers.nan_to_num(nan=float("-inf")).topk(min(2, peers.size(1)), dim=1).values
        nearest[nearest.isneginf()] = float("nan")
        support.append(nearest.nanmean(dim=1))
    return torch.stack(support, dim=1)


def detect(rows, labels, text_scores, image_similarity, count):
    label_indices = {label: index for index, label in enumerate(labels)}
    annotated = torch.tensor([label_indices[row["annotation_cls"]] for row in rows])
    support = image_support(image_similarity, annotated, len(labels))
    support = torch.where(support.isnan(), support.nanmean(dim=1, keepdim=True), support)
    scores = text_scores + 0.25 * support
    annotated_scores = scores.gather(1, annotated[:, None]).squeeze(1)
    alternatives = scores.scatter(1, annotated[:, None], float("-inf"))
    best_scores, best_labels = alternatives.max(dim=1)
    margins = best_scores - annotated_scores
    return [
        {"filename": rows[index]["filename"], "true_label": labels[best_labels[index].item()]}
        for index in margins.argsort(descending=True, stable=True)[:count].tolist()
    ]


def verify(rows, predictions, synset_map):
    mapping = dict(line.split("\t", 1) for line in synset_map.read_text(encoding="utf-8").splitlines())
    confirmed = {}
    for row in rows:
        filename = row["filename"]
        synset, _ = filename.split("_", 1)
        label = mapping[synset]
        if label != row["annotation_cls"]:
            confirmed[filename] = label

    predicted = {entry["filename"]: entry["true_label"] for entry in predictions}
    hits = predicted.keys() & confirmed.keys()
    corrected = sum(predicted[name] == confirmed[name] for name in hits)
    print(f"CLIP detections confirmed: {len(hits)}/{len(predictions)}")
    print(f"CLIP corrections confirmed among those detections: {corrected}/{len(hits)}")
    print(f"Annotations verified as incorrect: {len(confirmed)}")
    return [{"filename": name, "true_label": label} for name, label in sorted(confirmed.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL, help="Hugging Face ID or local model directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--synset-map", type=Path, help="Optional timm synset-to-lemma TSV for verification")
    parser.add_argument("--predictions", type=Path, default=ROOT / "clip_predictions.json")
    parser.add_argument("--output", type=Path, default=ROOT / "noisy_labels.json", help="Verified results path")
    args = parser.parse_args()

    rows = json.loads((ROOT / "experiment_1_infos.json").read_text(encoding="utf-8"))
    labels = sorted({row["annotation_cls"] for row in rows})
    if not 1 <= args.count <= len(rows) or min(args.batch_size, args.threads) < 1:
        parser.error("count must be within the dataset size and batch size and threads must be positive")
    torch.set_num_threads(args.threads)
    text_scores, image_similarity = encode_scores(rows, labels, args.model, args.device, args.batch_size)
    predictions = detect(rows, labels, text_scores, image_similarity, args.count)
    args.predictions.write_text(json.dumps(predictions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.synset_map:
        confirmed = verify(rows, predictions, args.synset_map)
        if len(confirmed) != args.count:
            raise ValueError(f"Expected {args.count} noisy labels, verified {len(confirmed)}")
        args.output.write_text(json.dumps(confirmed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
