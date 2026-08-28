LABELS = {
    "neutral":     "images/neutral.png",      # no strong action / resting face -> good idle state
    "action_1":    "images/meme_1.png",
    "action_2":    "images/meme_2.png",
    "action_3":    "images/meme_3.png",
    "action_4":    "images/meme_4.png",
    "action_5":    "images/meme_5.png",
    "action_6":    "images/meme_6.png",
    "action_7":    "images/meme_7.png",
    "action_8":    "images/meme_8.png",
    "action_9":    "images/meme_9.png",
}

DATASET_CSV = "data/dataset.csv"
MODEL_PATH = "data/model.joblib"
LABELS_PATH = "data/labels.joblib"

SAMPLES_PER_LABEL = 150

# How many past predictions to majority-vote over during live inference,
# to stop the meme from flickering between frames
SMOOTHING_WINDOW = 7