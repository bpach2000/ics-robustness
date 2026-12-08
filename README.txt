ADAPTIVE PREPROCESSING FOR ENHANCED ANOMALY DETECTION
IN INDUSTRIAL CONTROL SYSTEMS

Author: Brooke Pacheco
University of Arizona | M.S. Data Science Capstone

1. PROJECT OVERVIEW

This project investigates how contaminated training data affects machine
learning-based anomaly detection in industrial control systems (ICS).
It reproduces selected experiments from Ozbek et al., "Robustness of
Anomaly Detection Models for Industrial Control Systems under
Training-Time Data Contamination," and investigates a method for
reducing the effects of contamination.

The proposed method uses Isolation Forest to identify potentially
contaminated training observations before training Local Outlier Factor
(LOF). Multiple removal percentages are evaluated, and the percentage
with the highest validation F1-score is selected.

2. PROJECT DIRECTORY

ics-robustness/
    .venv/                    Python virtual environment
    data/                     Dataset and intermediate data files
    logs/                     Experiment execution logs
    results/                  Experimental results and figures
        adaptive_defense/     Initial adaptive filtering results
        baseline/             Clean baseline model results
        contamination/        Contaminated baseline model results
        defense/              Fixed-percentage filtering results
        expanded_defense/     Initial expanded removal-range experiments
        figures/              Generated plots and figures
        full_adaptive_defense/ Final adaptive filtering experiments
        updated_adaptive_defense/ Detailed removal-percentage experiments
    src/                      Python source code
        __pycache__/          Automatically generated Python cache
        adaptive_defense.py   Initial adaptive filtering experiment
        baseline.py           Clean baseline experiments
        baseline1.py          Alternate baseline script (verify version)
        contamination_backup.py  Backup contamination script
        contamination.py      Training data contamination methods
        defense_experiment.py Fixed-percentage filtering experiments
        evaluate.py           Threshold calibration and evaluation metrics
        expanded_defense.py   Expanded removal-range experiments
        experiment.py         Contaminated baseline experiments
        full_adaptive_defense.py  Final adaptive filtering experiments
        graphs.py             Graph generation
        models.py             Model configuration and training sampling
        plot_defens.py        Defense result plotting
        prepare_backup.py     Backup data preparation script
        prepare.py            Dataset cleaning
        preprocess.py         Feature preparation and normalization
        split.py              Dataset partitioning
        updated_adaptive_defense.py  Detailed removal-range experiments
        visualize_contamination.py   Contamination visualization
        visualize_results.py         Experimental result visualization
    .gitignore                Files excluded from Git tracking
    README.txt                Project documentation
    requirements.txt          Python package dependencies

The data directory contains the original SWaT data and intermediate
files produced during cleaning, partitioning, and normalization.
The results directories contain outputs from different experimental
stages. Earlier results are retained to show how the method developed.
The full_adaptive_defense directory contains the final adaptive results.

3. SOURCE CODE

The following scripts were used during project development. Some earlier
or backup scripts may be retained for reference.

prepare.py                 Loads and cleans the original SWaT dataset.
split.py                   Creates stratified train/validation/test splits.
preprocess.py              Prepares and normalizes model input features.
models.py                  Defines anomaly detection models and sampling.
evaluate.py                Calibrates thresholds and calculates metrics.
baseline.py                Evaluates models using clean training data.
contamination.py           Implements the three contamination strategies.
experiment.py              Evaluates models under contaminated training.
defense_experiment.py       Compares fixed Isolation Forest filtering
                           with random observation removal.
adaptive_defense.py         Evaluates the initial adaptive removal range.
expanded_defense.py         Investigates a wider removal range.
updated_adaptive_defense.py Examines removal percentages in greater detail.
full_adaptive_defense.py    Evaluates the final adaptive method across
                           all contamination conditions and seeds.

Visualization scripts, including graphs.py, plot_defens.py,
visualize_contamination.py, and visualize_results.py, generate plots
from experimental results. Backup or alternate scripts are not required
for the main experiment sequence unless explicitly needed.

baseline1.py, contamination_backup.py, and prepare_backup.py are
alternate or backup files based on their names. Their exact differences
from the main scripts have not been verified. __pycache__/ is generated
by Python and does not need to be committed to Git.

4. DATASET AND EXPERIMENTAL SETUP

The Secure Water Treatment (SWaT) dataset contains 449,919 observations
from a water treatment testbed. Approximately 88% are normal and 12%
are attack observations.

The data is cleaned, labels are converted to binary values (normal = 0,
attack = 1), and constant features are excluded from model inputs.
Timestamp and label columns are not used as input features. The
implementation retained 44 input features. MinMax normalization is
applied using parameters fitted on training data.

The dataset is partitioned into 70% training, 15% validation, and 15%
testing using stratified random splitting. Experiments use seeds 42,
123, and 456.

Partition counts for seed 42:

Partition       Normal      Attack      Total
Training        276,708     38,235      314,943
Validation       59,295      8,193       67,488
Testing          59,295      8,193       67,488
Total           395,298     54,621      449,919

Normal training observations form the clean training pool. Attack
observations from the training partition are reserved for contamination.
Validation and test observations are not used to generate contamination.

5. EXPERIMENT PROCESS

Step 1: Clean baseline

Four anomaly detection models are evaluated using clean training data:

- PCA: retains 90% of explained variance.
- OCSVM: RBF kernel, nu = 0.01, gamma = scale.
- Isolation Forest: 100 trees, maximum 256 samples per tree.
- LOF: 20 nearest neighbors.

PCA and Isolation Forest use the full normal training pool for the clean
baseline. OCSVM and LOF use a subset of 50,000 normal observations.

Step 2: Training data contamination

Three contamination strategies are evaluated at budgets of 1%, 3%, 5%,
and 10%, calculated relative to the clean training pool size.

Random injection: randomly selected attack observations are appended.
Similarity-targeted injection: attack observations closest to the clean
training centroid are appended.
Feature noise: selected normal observations are modified using Gaussian
noise scaled by feature standard deviations (factor 0.15). Modified
values are clipped to the interval [0, 1].

The first two strategies increase the training dataset size. Feature
noise modifies existing observations without increasing dataset size.

Step 3: Fixed-percentage filtering

Isolation Forest assigns anomaly scores to training observations.
The highest-scoring observations are removed at fixed percentages of
1%, 3%, and 5%. LOF is trained on the remaining observations.
Random removal at the same percentages serves as a comparison to
assess whether targeted filtering is more useful than reducing data size.

Step 4: Adaptive filtering

The initial adaptive experiment considers 0%, 1%, 3%, and 5% removal.
The final experiment considers 0%, 1%, 3%, 5%, 6%, 7%, 8%, 9%, and 10%.

Isolation Forest is trained once per condition. Its anomaly scores are
used to construct the candidate filtered datasets. A separate LOF model
is trained on each candidate dataset.

The validation partition is divided into two equally sized stratified
subsets. The first calibrates classification thresholds. The second
selects the candidate with the highest validation F1-score. Ties favor
the smaller removal percentage. The 0% candidate allows the original
training data to be retained if filtering does not improve performance.

The selected model is evaluated on the held-out test partition and
compared with the unfiltered LOF control under the same condition.
The final experiment includes 36 contaminated conditions and three
clean controls, for 39 conditions and 351 candidate LOF evaluations.
These candidate evaluations are not independent test experiments.

Step 5: Contamination removal analysis

The identities of injected or noise-modified observations are recorded
for analysis only. They are not used to rank or select observations
for removal. Filtering is evaluated by contamination removal rate,
normal data preservation, filtering precision, and remaining contamination.

6. RESULTS AND INTERPRETATION

Clean baseline (mean test F1 across three seeds):

PCA                 0.8175
OCSVM               0.8155
Isolation Forest    0.7394
LOF                 0.8875

LOF performed best among the four reproduced models on clean data,
but its performance declined substantially under random injection.
Isolation Forest was more stable under this contamination strategy,
which motivated its use as a preprocessing filter.

Fixed filtering:
Targeted Isolation Forest removal showed improvements over random
removal under random injection. Fixed removal percentages, however,
can remove too little contamination or too much normal data.

Adaptive filtering (mean test F1 across three seeds):

Random injection   Unfiltered   Initial (0-5%)   Final (0-10%)
1%                 0.3815       0.8490           0.8490
3%                 0.2659       0.7750           0.7750
5%                 0.2097       0.7602           0.7602
10%                0.2178       0.5282           0.7643
Overall mean       0.2687       0.7281           0.7871

The final method improved F1 in all 12 random injection conditions.
Performance remained unchanged in 24 of the 39 conditions, and three
feature-noise conditions showed minor decreases. The method therefore
should not be interpreted as equally effective against all contamination.

Removal percentage analysis under 10% random injection:

The 7% removal candidate achieved the highest validation F1 for all
three seeds, with a mean validation F1 of 0.7606. It removed 63.61% of
injected attack observations while preserving 98.66% of normal data.
Increasing removal to 10% removed 1,650 additional observations per
experiment, approximately 83.9% of which were normal on average.
Mean validation F1 decreased to 0.7452. This shows that removing more
contamination does not necessarily improve detection performance.

False alarms and missed attacks:
Under 10% random injection, mean false positive rate decreased from
94.50% to 0.38%, while mean false negative rate increased from 4.22%
to 36.44%. The higher F1-score reflects a better balance of precision
and recall, not an improvement in every metric. Missed attacks remain
an important concern for industrial systems.

7. RUNNING THE PROJECT

From the project root on Linux or macOS:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

Obtain the SWaT dataset through its authorized provider and place it
in the location expected by the preparation script. Do not redistribute
restricted dataset files without permission.

The intended experiment sequence is:

    python src/prepare.py
    python src/split.py
    python src/preprocess.py
    python src/baseline.py
    python src/experiment.py
    python src/defense_experiment.py
    python src/adaptive_defense.py
    python src/expanded_defense.py
    python src/updated_adaptive_defense.py
    python src/full_adaptive_defense.py

Earlier adaptive stages document the development process and are not
necessarily prerequisites for running the final adaptive experiment.
Check script arguments and dataset paths before running. Commands
above describe the intended sequence and have not been tested here.

The final adaptive experiment writes adaptive_results.csv and
candidate_selection.csv under results/full_adaptive_defense/.
The former contains selected-model results and paired unfiltered
controls; the latter contains candidate validation and filtering results.
Use the visualization scripts to generate figures from the saved CSVs.

8. LIMITATIONS AND CONCLUSION

The proposed method does not require the actual contamination budget or
identities of contaminated observations. It does require labeled
validation data for threshold calibration and candidate selection.
The evaluation uses one dataset and random stratified partitions, which
may not fully represent chronological deployment conditions. Multiple
candidate models also increase computation requirements.

The results support adaptive Isolation Forest preprocessing for LOF
under the evaluated random injection conditions. They emphasize the
importance of balancing contamination removal, normal data preservation,
false alarms, and missed attacks.

9. REFERENCE

Ozbek et al., "Robustness of Anomaly Detection Models for Industrial
Control Systems under Training-Time Data Contamination."

