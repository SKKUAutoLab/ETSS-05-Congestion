import json
from PIL import Image
import matplotlib.pyplot as plt

with open('dataset/pairtally_dataset/annotations/pairtally_annotations_simple.json', 'r') as f:
    annotations = json.load(f)
image_name = list(annotations.keys())[0]
annotation = annotations[image_name]
print(f"Positive class: {annotation['positive_prompt']}")
print(f"Negative class: {annotation['negative_prompt']}")
print(f"Positive count: {len(annotation['points'])}")
print(f"Negative count: {len(annotation['negative_points'])}")
