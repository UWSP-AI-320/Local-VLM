# qwen3.5:9b (lowres: all photos; highres: at most 50 photos per class, seed 0)

| evaluation | images | macro_f1 | accuracy | macro_f1_day | macro_f1_night | recall_common | recall_uncommon | high_confidence_share | accuracy_high_confidence | medium_confidence_share | accuracy_medium_confidence | low_confidence_share | accuracy_low_confidence | mean_seconds_per_image |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lowres / base | 7704.000 | 0.379 | 0.433 | 0.451 | 0.326 | 0.496 | 0.192 | 0.813 | 0.394 | 0.187 | 0.605 | 0.000 | nan | 1.141 |
| lowres / megadetector | 7704.000 | 0.357 | 0.415 | 0.394 | 0.306 | 0.456 | 0.260 | 0.185 | 0.867 | 0.477 | 0.350 | 0.000 | nan | 1.085 |
| highres / base (present classes only) | 229.000 | 0.829 | 0.751 | 0.687 | 0.723 | 0.813 | 0.952 | 0.908 | 0.740 | 0.092 | 0.857 | 0.000 | nan | 1.143 |
| highres / megadetector (present classes only) | 229.000 | 0.816 | 0.860 | 0.897 | 0.793 | 0.897 | 0.952 | 0.428 | 1.000 | 0.266 | 0.836 | 0.000 | nan | 0.993 |

## F1 per class

| class | lowres / base | lowres / megadetector | highres / base (present classes only) | highres / megadetector (present classes only) |
|---|---|---|---|---|
| BEAR | 0.684 | 0.689 | 0.952 | 0.976 |
| BOBCAT | 0.303 | 0.127 | nan | nan |
| COTTONTAIL | 0.190 | 0.187 | nan | nan |
| COYOTE | 0.502 | 0.433 | 1.000 | 0.400 |
| DEER | 0.588 | 0.565 | 0.949 | 0.938 |
| ELK | 0.669 | 0.685 | nan | nan |
| FOXGRAY | 0.009 | 0.019 | nan | nan |
| FOXRED | 0.344 | 0.214 | nan | nan |
| OPOSSUM | 0.179 | 0.186 | nan | nan |
| PORCUPINE | 0.132 | 0.157 | nan | nan |
| RACCOON | 0.563 | 0.531 | 0.756 | 0.949 |
| SNOWSHOEHARE | 0.125 | 0.183 | nan | nan |
| SQUIRRELSANDCHIPMUNKS | 0.273 | 0.207 | 0.486 | 0.714 |
| TURKEY | 0.820 | 0.771 | 1.000 | 0.933 |
| blank | 0.302 | 0.405 | 0.662 | 0.800 |

## High-confidence answers only

| evaluation | high_confidence_share | images | macro_f1 | accuracy | macro_f1_day | macro_f1_night | recall_common | recall_uncommon | mean_seconds_per_image | classes_present | night_images |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lowres / base | 0.813 | 6262.000 | 0.325 | 0.394 | 0.363 | 0.286 | 0.432 | 0.141 | 1.134 | 15.000 | 3896.000 |
| lowres / megadetector | 0.185 | 1423.000 | 0.721 | 0.866 | 0.935 | 0.665 | 0.836 | 0.629 | 1.626 | 14.000 | 797.000 |
| highres / base (present classes only) | 0.908 | 208.000 | 0.831 | 0.740 | 0.683 | 0.731 | 0.802 | 1.000 | 1.143 | 7.000 | 108.000 |
| highres / megadetector (present classes only) | 0.428 | 98.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.441 | 6.000 | 53.000 |
