# Reading the evaluation

Start with the main README for dataset requirements. The two scripts in `Foundation & Open-Vocabulary Segmentation Models/` answer different questions.

* `benchmark.py` converts a predicted mask to its enclosing box and compares it to the reference box. Inspect `mask_to_bbox` and `box_iou` together when checking coordinate conventions.
* `benchmark_promp.py` separates the text detector's box overlap from the overlap obtained after mask prediction. A missing detection should be distinguished from a poor mask.

Box IoU measures localization. Pixel-level Dice requires reference masks. Do not infer clinical accuracy from either the model confidence or a box match.

From the repository root, check syntax without any data or accelerator:

```bash
python -m py_compile "Foundation & Open-Vocabulary Segmentation Models/benchmark.py" "Foundation & Open-Vocabulary Segmentation Models/benchmark_promp.py"
```

For cluster execution review SAM3_CLUSTER.md first. Use approved local data, weights and separate output directories. Preserve the original split, prompt strategy and evaluation configuration when comparing runs.
