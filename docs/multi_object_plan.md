# Planned external evaluation on complex scenes

Status: planned after the readout protocol is stable. No external scores have been collected for this stage. Freeze image IDs, annotation versions, prompts, answer mapping, scoring code and cost budgets before opening model outputs. Never select settings on the evaluation images.

## 1. COCO 2017 validation images

Use the original scene without centering an animal. Keep every eligible image with a non-crowd cat or dog, excluding images with both species or only crowd annotations for the target. Report the full custom subset first. For the complex-scene analysis predefine a subset with at least three annotated non-crowd instances from at least two categories, including a non-target object. Report denominators by species and compare with simpler scenes. Count annotated instances and distinct categories separately. Report target area and distance from the center, since an animal may lie outside the mask.

Compare each fixed policy with its own original prompt and compare 16 versus 64 positions under identical prompts and numbers of reads. Report class recall, balanced accuracy, repaired and introduced errors and 10,000 paired bootstrap draws within class. Apply the existing practical improvement criteria: positive lower bound for the gain, increased cat recall and observed dog recall of at least 98%. Include uncertainty on dog recall. Designate the primary comparison before inference and adjust multiple secondary claims.

## 2. Presence and relations

Build and validate a separate answer evaluator before using POPE or GQA. The current two-logit animal classifier cannot score these tasks. Use POPE's random, popular and adversarial splits for object presence. Use GQA Balanced validation for multi-object relations, attributes and spatial reasoning. Start with a stratified 1,000-question cost pilot (seed 173), then evaluate the planned full split. Track multiple questions per image, resample by image, and check image overlap with COCO by ID and content. Do not count overlapping images as independent replication.

For scenes with both cats and dogs use unambiguous presence or relation questions in a separate analysis. Do not force a single species label. Keep negative outcomes and report resource use, including visual encoding and the number of language reads.
