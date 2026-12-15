from multiversum import Config
from fairml_datasets import Datasets
from fairml_datasets.collections import Corpus

datasets = Datasets(include_large_datasets=True)
dataset_ids = datasets.get_ids()

pairs = [
    {"dataset_id": scenario.dataset_id, "sensitive": scenario.sensitive_columns}
    for scenario in Corpus()
]

dimensions = {
    "seed": [
        80539,  # Dept. of Statistics
        80538,  # MCML
        34127,  # University of Trieste
        20742,  # UMD
        44799,  # MPI SP
    ],
    "processing": [
        "none",
        "pre_LFR",
        "pre_DisparateImpactRemover",
        "in_AdversarialDebiasing",
        "in_MetaFairClassifier",
        "in_GerryFairClassifier",
        "in_GridSearchReduction",
        "post_CalibratedEqOddsPostprocessing",
    ],
    "dataset_preprocessing": ["BinaryLabelDataset"],
    "datasets": pairs,
}

config = Config(
    dimensions=dimensions,
    stop_on_error=False,
    cell_timeout=int(60 * 60),  # in seconds
)
