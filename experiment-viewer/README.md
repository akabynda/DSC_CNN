# Reading DSC curves with PointNet

**Start here.** Download and extract the repository, then open
[index.html](index.html) in a recent browser with JavaScript enabled.
Keep `assets/`, `data/` and `figures/` beside it. The viewer runs offline. It needs
no server, Python installation or GPU. GitHub displays the HTML source on its file page.

PointNet locates thermal events in differential scanning calorimetry (DSC) plots.
A peak is marked at its extremum. A glass transition (Tg) is marked at its center.
Each event can also have two boundaries, which can be reported in either order.

## Try a comparison

1. **Study guide.** Toggle the two boundary methods on the third event of figure 313.
   Both locate the peak. The largest boundary error across both points and both axes
   changes from 18.94 to 1.99 input pixels. Select **Inspect this event** to check
   the complete plot. This example illustrates the scoring rule.
2. **Compare.** Choose any two settings as A and B. The table shows results over
   the same 1,000 synthetic validation plots. A change is the score for B minus
   the score for A. A change of 1 pp means one percentage point.
3. **Figures.** Browse successes and failures with the subset menu. Select a
   marker or event row to zoom both views. The arrow keys change figures.
   The subset affects this inspection only. Curve IDs are local to a model.
   To share a view, append its copied ID to `index.html` in the same release.
4. **Filters.** Follow the original candidates for an upward peak, downward
   peak or Tg. Compare the highest score with the extreme vertical position
   or the point nearest the median horizontal position for Tg.
5. **Thresholds & tolerance.** Move the sliders to inspect sensitivity. Export
   the table of scores, the confidence sweep or the tolerance sweep using the
   CSV links in the footer. The sliders leave the reported comparisons unchanged.

## What changed between experiments?

| Question | Controlled comparison |
| --- | --- |
| Which centers are found? | The original detector, a full penalty on adjacent background cells, three possible events per cell, two event maps in one network, separate peak and Tg networks, and learned curve links. |
| Which responses should be retained? | The combined detector with and without selection by confidence, alternatives based on shape, and learned filters. Use the same cutoff when isolating a filter. |
| Can the boundary positions improve? | Cross direct prediction and local refinement with mean and maximum error losses. Compare the before and after outputs on identical weights to isolate the correction. |
| How much should images repeat? | Present 80,000 images to each specialist using 10,000 × 8, 40,000 × 2 or 80,000 × 1. |
| What changes with more training data? | Double the number of unique images and keep two passes. Both data volume and the number of optimization steps increase. |

The combined detector uses independent peak and Tg networks with the full
background penalty. The selected rule keeps the most confident response in
each group of one predicted curve and type. Each pair of group members must
be within 8 pixels on both axes. Shape breaks exact score ties. The cutoff is
0.40, fixed for the boundary, reuse and scaling experiments. The 0.45 setting
is the original unfiltered comparison threshold. The four original score
and shape filters have a separate pass or fail check at that shared threshold.
Their shared 0.40 comparison and the shared cutoffs for learned filters
are diagnostic. The 8-pixel grouping distance
and the 4-pixel scoring tolerance serve different purposes.

For full pairs, Mean averages four Smooth L1 penalties. Its coordinate errors
are fractions of the image width and height scaled by 110 for X and 100 for Y.
Max applies Smooth L1 to the largest absolute coordinate error in pixels divided
by four. Both the scaling and aggregation change. Each loss uses the better of
the two possible boundary assignments. The local head reads
an 11 × 11 feature window around each proposal and learns a correction. The
initial and refined estimates each receive half of the boundary loss.

## Validation scores

The original detector matched both peaks in 38 of the 140 close pairs.
Three responses per cell raised that count to 53 and increased extras from
5,759 to 16,749. The selected 8 px rule had 2,329 extras and matched both
peaks in 2 pairs. The viewer can isolate those cases in **Figures**.

<details>
<summary>Show all detector, filter, boundary and reuse comparisons</summary>

Use the selected cutoffs below. An extra is an unmatched eligible response.
Full pairs count successes out of 16,606. Close counts pairs with both peaks
found out of 140. Each stage uses its own control. The selected confidence rule
also serves as Direct + Mean, and Refined + Max supplies the repeated control.

| Method | Cutoff | Center F1 | Extras | Full pairs | Close | Link F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1 · Detector design** | | | | | | |
| Original PointNet | 0.60 | 0.49910 | 5,759 | 4,584 | 38 | 0.7234 |
| Full background penalty | 0.40 | 0.57926 | 5,936 | 5,362 | 30 | 0.7105 |
| Three responses per cell | 0.35 | 0.40089 | 16,749 | 5,009 | 53 | 0.7241 |
| One CNN, two maps | 0.55 | 0.49752 | 8,227 | 4,958 | 48 | 0.7203 |
| Two independent CNNs | 0.60 | 0.54215 | 6,523 | 5,661 | 36 | 0.5755 |
| Learned curve links | 0.60 | 0.50287 | 5,937 | 4,643 | 40 | 0.6148 |
| **2 · Combined detector and filters** | | | | | | |
| Two CNNs + full background | 0.45 | 0.62279 | 3,003 | 5,602 | 10 | 0.5703 |
| Highest score · 4 px | 0.40 | 0.68860 | 2,424 | 6,025 | 3 | 0.5532 |
| Peak extreme / Tg median · 4 px | 0.40 | 0.68780 | 2,436 | 5,983 | 3 | 0.5546 |
| Highest score · 8 px | 0.40 | 0.68974 | 2,329 | 6,021 | 2 | 0.5543 |
| Peak extreme / Tg median · 8 px | 0.40 | 0.68780 | 2,358 | 5,970 | 2 | 0.5561 |
| Confidence · 8 px · shape on ties | 0.40 | 0.68974 | 2,329 | 6,021 | 2 | 0.5543 |
| **2 · Learned filters** | | | | | | |
| Learned links · no filter | 0.45 | 0.63674 | 3,142 | 5,970 | 15 | 0.4497 |
| Learned links + highest score · 4 px | 0.40 | 0.67315 | 3,888 | 6,397 | 18 | 0.4239 |
| Learned links + highest score · 8 px | 0.40 | 0.67353 | 3,854 | 6,392 | 18 | 0.4245 |
| Original scores · no filter | 0.45 | 0.62004 | 2,949 | 5,653 | 12 | 0.5634 |
| Adjusted scores | 0.15 | 0.62507 | 2,579 | 5,656 | 8 | 0.5697 |
| Original + highest score · 4 px | 0.40 | 0.68800 | 2,292 | 6,050 | 2 | 0.5517 |
| Adjusted + highest score · 4 px | 0.10 | 0.68882 | 2,049 | 6,039 | 0 | 0.5567 |
| Original + highest score · 8 px | 0.40 | 0.68852 | 2,224 | 6,046 | 0 | 0.5513 |
| Adjusted + highest score · 8 px | 0.10 | 0.68905 | 2,024 | 6,037 | 0 | 0.5557 |
| **3 · Boundary localization** | | | | | | |
| Direct + Mean | 0.40 | 0.68974 | 2,329 | 6,021 | 2 | 0.5543 |
| Direct + Max | 0.40 | 0.68386 | 2,259 | 6,447 | 1 | 0.5485 |
| Refined + Mean | 0.40 | 0.68419 | 2,364 | 6,618 | 2 | 0.5622 |
| Refined + Max | 0.40 | 0.68503 | 2,264 | 6,975 | 2 | 0.5606 |
| Before refinement · Mean | 0.40 | 0.68419 | 2,364 | 5,900 | 2 | 0.5622 |
| Before refinement · Max | 0.40 | 0.68503 | 2,264 | 6,347 | 2 | 0.5606 |
| **4a · Training image reuse** | | | | | | |
| 10,000 × 8 · Repeated | 0.40 | 0.68503 | 2,264 | 6,975 | 2 | 0.5606 |
| 40,000 × 2 · Hybrid | 0.40 | 0.68675 | 2,113 | 7,147 | 4 | 0.5699 |
| 80,000 × 1 · Single pass | 0.40 | 0.68238 | 2,051 | 7,008 | 2 | 0.5590 |

</details>

### Two passes at each training set size

| Unique plots | Center F1 | Found / 17,264 | Extras | Correct pairs / 16,606 | Both close peaks / 140 | Fit hours |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40,000 | 0.68675 | 10,133 | 2,113 | 7,147 (43.04%) | 4 | 1.88 |
| 80,000 | 0.73650 | 11,292 | 2,108 | 8,285 (49.89%) | 4 | 3.72 |
| 160,000 | 0.78229 | 12,300 | 1,882 | 9,462 (56.98%) | 11 | 7.53 |
| 320,000 | 0.80721 | 12,839 | 1,708 | 10,167 (61.22%) | 11 | 14.55 |

The 40,000 × 2 control reuses the hybrid weights. All larger models start
from the same initialization. During scaling each specialist has eight
validation checks. The first minimum of total validation loss selects its
checkpoint. Times cover both networks including validation on one RTX 3070 Ti.
Image generation can overlap training and is excluded from fit times.
The training sets are nested. Each specialist attempts 6,672, 13,344,
26,688 or 53,376 optimizer steps respectively. This comparison does not
isolate the effect of more images from the effect of more updates.

At 160,000 and 320,000 plots, both centers are found in 11 close pairs,
but three pairs are gained and three lost. Of the 11,661 complete pairs
whose centers both detectors found, 9,292 and 9,699 pairs respectively
pass the endpoint tolerance. Select these two runs in **Compare** to
inspect the differences.

## How to read the measurements

- **Center F1** is twice the number of matched centers divided by the sum of
  visible centers and eligible predictions. One prediction can match one
  center within ±4 pixels on each axis at 640 × 384. Location is scored
  independently of event type. Peak and Tg coverage use the reference type.
- **Full pairs** counts correct pairs among all 16,606 visible complete pairs.
  Both endpoints must meet the same tolerance under a single assignment.
  Missing the center fails the pair. **Given center** restricts the denominator
  to complete pairs whose centers were found.
- **Visibility.** Of 17,264 visible centers, 605 have one visible boundary
  and 53 have none. A single visible endpoint is scored separately against
  the prediction with lower mean scaled Smooth L1 before the pixel tolerance
  is applied. Hidden centers and their associated
  targets are excluded. See [the visibility policy](../docs/geometry.md#visibility).
- **Close peaks** counts how many of 140 pairs on different reference curves
  have two distinct matches in the same or neighboring reference map cells.
  **Split groups** also requires both predictions to be peaks assigned to
  different curves. **Link F1** measures same-curve links between matched
  centers. The common-center table fixes the matched set across A and B.
- **Tolerance AUC** integrates the score from 0 to 8 pixels by the trapezoidal
  rule, then divides by 8. Matching is repeated at each 0.25-pixel increment.

These are descriptive validation results with one training seed per setup.
The same validation set was used for model selection. Events within a plot are
correlated. Performance on independently annotated article figures remains
unmeasured. The viewer contains saved predictions and labels for inspection.
It does not train a model or include training images, test figures or weights.

## Data and checks

The synthetic plots were generated with the project's
[pinned generator](https://github.com/akabynda/dsc-read-bench/tree/00f9f530036216f40d970ca7d9470162b7619699),
based on Ahmed H. Biby's [*dsc-read-bench: Can AI read a DSC curve?*](https://github.com/ahbi8358/dsc-read-bench)
(2026). See the [citation](https://github.com/akabynda/dsc-read-bench/blob/00f9f530036216f40d970ca7d9470162b7619699/CITATION.cff)
and [data attribution](https://github.com/akabynda/dsc-read-bench/blob/00f9f530036216f40d970ca7d9470162b7619699/LICENSE-DATA).
These are newly generated validation views. The viewer stores the 640 × 384
RGB inputs as lossless WebP and draws predictions separately.

From the repository root, run `node experiment-viewer/tools/check.js` to verify
the offline loader, packed scores, figure links, interface actions and CSV
values with Node.js 22 or later.

For an optional browser check, run `node experiment-viewer/tools/check-browser.js`
with Chrome installed and the `playwright` package available to Node. It opens
the local `index.html` without a server or network, checks mouse and touch
interactions, and reads back a downloaded scores CSV. These developer tools
are not needed to view the results.

The optional [packer](tools/pack.py) converts a study export
with `review/validation.js`, `centers/results/images.json` and the matching
`centers/results/images/*.png` files. It checks the fixed validation manifest
and every decoded pixel. The shipped viewer already contains the packed data.
To repack, replace `STUDY_EXPORT` below with the study export directory.

```sh
python -B -X utf8 experiment-viewer/tools/pack.py --source STUDY_EXPORT
```
