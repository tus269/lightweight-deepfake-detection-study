Dear Editor-in-Chief,

We submit the manuscript "Foundation-Model Distillation for a Lightweight Deepfake Detector: Smaller Gains on Replication and Uncertain Transfer" for consideration as a Regular Article in IEEE Access.

The paper asks how much a compact face-forgery detector gains from distilling a foundation-model detector, and how firmly that gain holds once it is replicated and once confounds are checked. The student is MobileNetV4-Small, which has 2.5 million inference parameters, and the teacher is a CLIP ViT-L/14 detector.

The hypotheses, analysis plan and decision margins were registered before the confirmatory runs. Every later analysis is labelled as post hoc, and we did not change any registered verdict.

The main findings are as follows:

- **Size of the gain.** In the registered session, distillation raised cross-dataset video AUROC by 3.4 points. Matched-recipe replications in later sessions gave about one point.
- **Low false-positive rates.** At a 5% false-positive rate, distillation detected four to seven more fakes per hundred in the registered session.
- **Independent test sets.** No session showed a reliable gain on DeepFakeDetection or WildDeepfake. On confound-flagged 2026 generated video, the distilled students scored below the baseline.
- **Deployment cost.** Distilled MobileNetV4-Small reaches roughly the accuracy of EfficientNet-B0 and runs 2.5 to 4 times faster on one CPU thread.

We think the paper suits IEEE Access readers who build or evaluate detectors for low-cost hardware. It reports an effect size that has been replicated and checked for confounds, rather than a single-run improvement. It also gives concrete guidance on when distillation is worth its cost.

This manuscript has not been published and is not under consideration elsewhere. All authors have approved the submission and declare no conflict of interest. [Edit if needed.] Supplementary Material, including 20 tables and 3 figures, accompanies the submission. Code, notebooks, the preregistration with its addenda, result files and analysis scripts are public at https://github.com/tus269/lightweight-deepfake-detection.

Sincerely,
[Corresponding author name, affiliation, e-mail]
