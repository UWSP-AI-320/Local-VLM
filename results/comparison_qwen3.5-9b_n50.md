# qwen3.5:9b, at most 50 photos per class

| evaluation | images | macro_f1 | accuracy | macro_f1_day | macro_f1_night | recall_common | recall_uncommon | high_confidence_share | accuracy_high_confidence | medium_confidence_share | accuracy_medium_confidence | low_confidence_share | accuracy_low_confidence | mean_seconds_per_image |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lowres / base | 750.000 | 0.370 | 0.363 | 0.562 | 0.295 | 0.495 | 0.211 | 0.791 | 0.322 | 0.209 | 0.516 | 0.000 | nan | 1.187 |
| lowres / megadetector | 750.000 | 0.358 | 0.364 | 0.520 | 0.279 | 0.453 | 0.263 | 0.137 | 0.903 | 0.528 | 0.343 | 0.000 | nan | 1.080 |
| highres / base | 229.000 | 0.829 | 0.751 | 0.687 | 0.723 | 0.813 | 0.952 | 0.908 | 0.740 | 0.092 | 0.857 | 0.000 | nan | 1.313 |
| highres / megadetector | 229.000 | 0.803 | 0.856 | 0.883 | 0.793 | 0.873 | 0.952 | 0.428 | 0.990 | 0.266 | 0.836 | 0.000 | nan | 0.976 |

## F1 per class

| class | lowres / base | lowres / megadetector | highres / base | highres / megadetector |
|---|---|---|---|---|
| BEAR | 0.711 | 0.652 | 0.952 | 0.976 |
| BOBCAT | 0.453 | 0.305 | nan | nan |
| COTTONTAIL | 0.131 | 0.118 | nan | nan |
| COYOTE | 0.353 | 0.282 | 1.000 | 0.400 |
| DEER | 0.555 | 0.454 | 0.949 | 0.938 |
| ELK | 0.750 | 0.786 | nan | nan |
| FOXGRAY | 0.000 | 0.000 | nan | nan |
| FOXRED | 0.364 | 0.267 | nan | nan |
| OPOSSUM | 0.148 | 0.182 | nan | nan |
| PORCUPINE | 0.159 | 0.273 | nan | nan |
| RACCOON | 0.473 | 0.482 | 0.756 | 0.949 |
| SNOWSHOEHARE | 0.148 | 0.194 | nan | nan |
| SQUIRRELSANDCHIPMUNKS | 0.246 | 0.271 | 0.486 | 0.706 |
| TURKEY | 0.851 | 0.809 | 1.000 | 0.857 |
| blank | 0.215 | 0.292 | 0.662 | 0.800 |
