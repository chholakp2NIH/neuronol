from pathlib import Path

from _eegacamp import delete_recording_from_db

from neuronol.io.dbmanager import DBManager

# Given
recording_data_dir = Path.home() / "data/bids/eegacamp" / "sub-003/ses-studyvisit2/eeg/"
fpath_db = Path.home() / "data/bids/eegacamp" / "derivatives/imaging.db"

# Connect to db
db_manager = DBManager(fpath_db)

# # Add entries to db
# db_manager.add_row_to_table("participants", ("sub_id",), [(3,)])
# db_manager.add_row_to_table(
#     "recordings",
#     ("sub_id", "ses_id"),
#     [(3, "studyvisit2"), (2, "studyvisit2"), (2, "studyvisit3")],
# )

# Delete recording entries from db (if exist)
delete_recording_from_db(recording_data_dir, db_manager)
