# Guard override: separate experiment

Hard-negative mining was enabled by overriding the deer_detection pipeline's
annotation-completeness guard in-process (tools/haar_hardneg_experiment.py).
The dataset's annotations are not confirmed to be complete, so some mined "hard
negatives" may be unlabelled deer. Report these results separately from the
guarded pipeline's results, with this caveat.
