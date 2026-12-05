# Third-party attribution

The scoring implementation in `src/eval/official_utility.py` incorporates the [PhysioNet/CinC Challenge 2019 evaluation code](https://github.com/physionetchallenges/evaluation-2019). Its BSD 2-Clause terms are reproduced in [LICENSE-PhysioNet.txt](LICENSE-PhysioNet.txt).

The signature view implements features described by James Morrill and colleagues in [The Signature-Based Model for Early Detection of Sepsis From Electronic Health Records in the Intensive Care Unit](https://doi.org/10.23919/CinC49843.2019.9005805). It preserves the feature layout of their [PhysioNet challenge submission](https://physionetchallenges.github.io/2019/results/), with the channel settings documented in the README. The original submission's author notice and license are reproduced in [AUTHORS-PhysioNet-signature.txt](AUTHORS-PhysioNet-signature.txt) and [LICENSE-PhysioNet-signature.txt](LICENSE-PhysioNet-signature.txt).

The completion model follows Cao et al., [BRITS: Bidirectional Recurrent Imputation for Time Series](https://papers.nips.cc/paper_files/paper/2018/hash/734e6bfcd358e25ac1db0a4241b95651-Abstract.html).

The dataset is distributed by PhysioNet under its own access and reuse terms. This repository contains the experiment implementation and instructions for obtaining the data from PhysioNet.

