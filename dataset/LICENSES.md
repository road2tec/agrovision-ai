# Licenses

## Dataset
CornWeed Dataset (Iqbal, Manss, Scholz, Koenig, Igelbrink, Ruckelshausen; DOI 10.5281/zenodo.7961764)
is licensed under **Creative Commons Attribution 4.0 International (CC-BY-4.0)** -
https://creativecommons.org/licenses/by/4.0/ . The images in this directory are a re-encoded (PNG -> JPEG) subset;
labels were class-remapped. Changes were made. Please cite the original record when using or redistributing.

## Code and models
- Ultralytics (AGPL-3.0) is used for training/inference; the official YOLOv8-MLD repository
  (vanillazrn/YOLOv8-MLD) is an Ultralytics fork under AGPL-3.0 and publishes no weights or data. The MLD modules in
  `research/` are an independent re-implementation from the paper description, also distributed under AGPL-3.0 terms.
- Trained weights derive from COCO-pretrained YOLOv8n (Ultralytics, AGPL-3.0).
