# v32 | RouteGap novelty screen and proposed study plan

Focused screen of 15 records, not a systematic review or a priority claim. Full-text checks focused on the first two papers. Remaining entries were screened at abstract level. Search themes included vision encoder background patches, indirect object information, attention knockout, causal tracing and visual token pruning.

## Closest work and scope
1. [HaloTok](https://arxiv.org/abs/2612.06293), Fig. 4 and supplementary Table 18. Video halo-only readout, intact, direct object-to-halo knockout, random far-edge control and all object-to-exterior knockout. Its four conditions are not the factorial below. The important additional contrast is keeping source-to-retained open while replacing source-to-other. Hard masking renormalizes attention. Compare within a common implementation before attributing differences to mechanisms.
2. [Pathways of Visual Information Flow](https://arxiv.org/abs/2607.03358). Direct and query-mediated paths to final token, knockout and corrupted patching. Our recipient split lies inside the vision encoder.
3. [Mechanisms of Object Localization](https://arxiv.org/abs/2605.19792). Localization, knockout and mediation. Causal interventions alone cannot establish novelty.
4. [FCCT](https://arxiv.org/abs/2511.05923). Object tracing and hallucination. Treat failure prediction as a separate validation task.
5. [What's in the Image?](https://arxiv.org/abs/2411.17491). Query storage and layerwise flow motivate a prompt control.
6. [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588). Background tokens can carry global information.
7. [CLIP explainability](https://arxiv.org/abs/2304.05653). Localization maps address a different outcome.
8. [FlowCut](https://arxiv.org/abs/2505.19536). Information flow for pruning, rather than a factorial prediction error.
9. [FastV](https://arxiv.org/abs/2403.06764). Layer-dependent acceleration.
10. [VisionZip](https://arxiv.org/abs/2412.04467). Compression baseline.
11. [SparseVLM](https://arxiv.org/abs/2410.04417). Token sparsification.
12. [PruMerge](https://arxiv.org/abs/2403.15388). Adaptive token reduction.
13. [TokenPacker](https://arxiv.org/abs/2407.02392). Visual projection.
14. [VLM-Pruner](https://arxiv.org/abs/2512.02700). Spatial coverage and fusion.
15. [ToDRE](https://arxiv.org/abs/2505.18757). Diversity and task relevance.

## Primary estimand
C = source positions, R = retained, U = other exterior. Independently allow native C keys/values for R and U queries or replace them with matched reference K/V throughout the encoder. Read R only. The gates manipulate edge groups, not disjoint paths. Predict d11 by d10 + d01 - d00. Report observed minus predicted on paired logit contrast scale, absolute error per pair and both conditional effects. Negative interaction alone cannot identify redundancy.

Archived 600-pair audit: d11 1.30544, d10 2.66722, d01 -0.02480, d00 0. Mean residual -1.33698, negative in 543 pairs. Mean absolute residual 1.44759. The U gate effect differs with R open (-1.36178) versus closed (-0.02480). These observations motivated follow-up and are not independent validation.

## Next steps
1. Finish existing eleven sensitivity comparisons with paired IDs and Holm correction. Keep the original endpoint. Do not substitute open readouts.
2. Separate COCO engineering pilot (100 images proposed). Map masks through crop and connector. Exclude mixed boundary positions in a sensitivity check. Pair each original with a target-removed image identical outside C. Fix question, object categories, K and R across four cells. Define d as half the original minus edited yes/no margin. Verify closed control, matched non-target edits and random edge knockouts. Compare hard cut and replay. Check Full sensitivity before interpreting weak results.
3. Freeze a new protocol before independent images. Specify eligibility, thresholds, cluster resampling by image, primary contrast and sample size using pilot variance and minimum meaningful effect. Report nulls and reversals. Test other-object versus background recipients with distance and size controls. Replicate on a second encoder before general claims.
4. Only then explore GQA/POPE and practical failure prediction. No algorithm claim without a deployable signal and independent comparison.
