# RouteGap • local decision specification, 2026-12-17

Recorded before running pilot labels through the model. This is local, not an externally timestamped registration. Unit is one photo pair from the fixed manifest. Two disjoint smoke units are excluded. Use all 48 pilot pairs, no exclusions or optional stopping. Fixed far K=16, replay FP32, original positions, one closed question. Raw first-token margin m = logit(" cat") - logit(" dog"). For cell ab take d_ab = [m(cat) - m(dog)]/2. Interaction I = d11 - d10 - d01 + d00. Two-sided departure, no preferred sign. Percentile bootstrap of pairs at 95%, seed 173, 10000 draws. Thresholds in configs/plan.json.
1. Invalid if preprocessing changes exterior pixels, geometry overlaps, native or closed check >0.002 on the two answer logits, data incomplete or nonfinite.
2. Model inadequate if full balanced accuracy <0.85 or full both-correct <0.70. Ties predict dog.
3. Require mean d11 >=0.50 nat and strict d11>0 fraction >=0.70. Otherwise no usable signal.
4. GO if abs(mean I)>=0.50 nat AND 95% CI excludes zero. Otherwise stop expansion. CI strictly inside (-0.5,0.5) rules out the practical threshold under this design. Wider unresolved CI is inconclusive. No threshold changes. One implementation-only repair allowed, with old trace preserved. Probe training and final test require GO. No substitution of another contrast.
