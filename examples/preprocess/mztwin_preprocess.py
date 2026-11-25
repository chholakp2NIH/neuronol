from pathlib import Path

from neuronol.preprocess.preprocessor import Preprocessor

# Given
recording_data_dir = (
    # Path.home() / "data/bids/imotions-sample/sub-001/ses-studyvisit4/eeg"
    Path.home()
    / "data/bids/imotions-sample/sub-xx/ses-studyvisit2/eeg"
)
fpath_mne_raw = recording_data_dir / "sub-xx_task-all_eeg.fif"
fpath_mne_report = recording_data_dir / "sub-xx_task-all_preprocessreport.html"

# Create a preprocessor
preproc = Preprocessor(
    fpath_mne_raw, fpath_mne_report, clean_cardiac="ssp", clean_ocular="ica"
)

# Read raw data
preproc.read_raw_data()

# Find artifacts ICs
preproc.find_artifact_ic("ocular")
# preproc.create_ocular_epochs_from_events()
