"""
lab_config.py — CSE407 Dark Data Lab
Single source of truth for experiment paths, tier thresholds, policy
cutoffs and model hyperparameters.

Every pipeline script imports from here, so a value is changed in exactly
one place. Previously the tier thresholds (0.80 / 0.60) and the lifecycle
cutoffs (5 yr / 3 yr) were copy-pasted across four separate files and
drifted apart between the synthetic and the real variants.
"""

# ---------------------------------------------------------------------------
# Filesystem layout
#
# These paths are identical inside the LXC containers and in a local
# checkout: inside a container every script lives flat in /root, so the
# datastore is a shared bind mount rather than a repo subdirectory.
# ---------------------------------------------------------------------------
BASE     = "/mnt/datastore"
WHITE    = f"{BASE}/white"
GREY     = f"{BASE}/grey"
DARK     = f"{BASE}/dark"
RESULTS  = f"{BASE}/results"
COLD     = "/mnt/cold-archive"

# Where downloaded source archives are staged before the corpus is built.
RAW      = f"{BASE}/real-datasets"

# ---------------------------------------------------------------------------
# Class taxonomy
# ---------------------------------------------------------------------------
CLASSES       = ["white", "grey", "dark"]
LABEL_MAP     = {"white": 0, "grey": 1, "dark": 2}
TARGET_NAMES  = ["White", "Grey", "Dark"]

# File extension -> integer code. Unlisted extensions share EXT_UNKNOWN.
EXT_CODES = {
    ".csv": 0, ".json": 1, ".log": 2, ".bak": 3, ".tmp": 4,
    ".txt": 5, ".eml": 6, ".html": 7, ".htm": 8, ".xml": 9,
    ".gz": 10, ".tar": 11, ".pdf": 12,
}
EXT_UNKNOWN = 13

# ---------------------------------------------------------------------------
# RQ2 — confidence tiering on the predicted dark probability
# ---------------------------------------------------------------------------
THRESH_HIGH = 0.80   # prob_dark >= THRESH_HIGH -> high-confidence ROT
THRESH_MED  = 0.60   # prob_dark >= THRESH_MED  -> uncertain ROT
                      # prob_dark <  THRESH_MED  -> salvageable

# ---------------------------------------------------------------------------
# RQ3 — lifecycle policy thresholds
# ---------------------------------------------------------------------------
CUTOFF_YEARS_A     = 5    # Group A / C: files older than this are "aged"
COLD_MIGRATE_YEARS = 3    # Group B: aged survivors migrate to cold storage
ROT_HIGH_THRESHOLD = THRESH_HIGH   # Group B deletes ML-identified ROT above this

# ---------------------------------------------------------------------------
# Classifier hyperparameters
# ---------------------------------------------------------------------------
RF_ESTIMATORS    = 200
RF_MAX_DEPTH     = 12
RF_MIN_LEAF      = 3
RANDOM_STATE     = 42
SAMPLE_SEED      = 7      # seeds the random read offset when sampling content
READ_WIN         = 4000   # bytes of content sampled per file

TFIDF_MAX_FEATURES = 3000
TFIDF_NGRAM_RANGE  = (1, 2)
TFIDF_MIN_DF       = 3

# RAM guard: CT203 runs with 512 MB, so each class is capped before the
# feature matrix is built. Confidence tiering still runs over the full
# dark set, in batches.
PER_CLASS_CAP = 3000
BATCH_SIZE    = 5000

# Stratified 70 / 15 / 15 train / validation / test split.
TEST_SIZE       = 0.15
VAL_FRACTION    = 0.1765   # 15/85 of the train+validation pool

# Minimum samples per class before StratifiedKFold is meaningful.
MIN_CLASS_SAMPLES = 10

# ---------------------------------------------------------------------------
# Corpus sizing
# ---------------------------------------------------------------------------
TARGET_CORPUS_GB = 20.0   # authentic corpus target (lab range: 15-30 GB)
