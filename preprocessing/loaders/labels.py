"""Integer label mappings for the standalone corpus loaders."""


class UnifiedEmotionConfig:
    """Map corpus labels to integer IDs, using -1 for unrecognized labels."""

    LABEL_MAP = {
        "neutral": 0,
        "happy": 1,
        "sad": 2,
        "angry": 3,
        "fear": 4,
        "disgust": 5,
        "surprise": 6,
    }

    ID_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}

    # MER uses a separate class order with a worried label.
    MER_LABEL_MAP = {
        "neutral": 0,
        "surprise": 1,
        "worried": 2,
        "sad": 3,
        "happy": 4,
        "disgust": 5,
        "angry": 6,
    }

    @staticmethod
    def map_meld(label):
        """Normalize MELD labels such as joy, sadness, and anger."""
        label = label.lower()
        if label == "joy":
            return 1
        if label == "sadness":
            return 2
        if label == "anger":
            return 3

        return UnifiedEmotionConfig.LABEL_MAP.get(label, -1)

    @staticmethod
    def map_iemocap(label):
        """Group excitement with happiness and frustration with anger."""

        mapping = {
            "neu": 0,
            "hap": 1,
            "exc": 1,
            "sad": 2,
            "ang": 3,
            "fru": 3,
            "fea": 4,
            "dis": 5,
            "sur": 6,
            "oth": -1,
            "xxx": -1,
        }
        return mapping.get(label, -1)

    @staticmethod
    def map_MER(label):
        return UnifiedEmotionConfig.MER_LABEL_MAP.get(label, -1)

    @staticmethod
    def map_ravdess(label_code):
        """Map the two-digit emotion code, grouping calm with neutral."""

        mapping = {"01": 0, "02": 0, "03": 1, "04": 2, "05": 3, "06": 4, "07": 5, "08": 6}
        return mapping.get(label_code, -1)

    @staticmethod
    def map_msp_podcast(label):
        """Group MSP-Podcast labels by their nearest shared emotion class."""
        label = str(label).lower()
        mapping = {
            "neutral": 0,
            "happiness": 1,
            "happy": 1,
            "sadness": 2,
            "sad": 2,
            "anger": 3,
            "angry": 3,
            "confused": 6,
            "depressed": 2,
            "disappointed": 2,
            "excited": 1,
            "annoyed": 3,
            "amused": 1,
            "concerned": 4,
            "frustrated": 3,
            "fear": 4,
            "disgust": 5,
            "surprise": 6,
            "contempt": 5,
            "other": -1,
        }
        return mapping.get(label, -1)

    @staticmethod
    def map_MAFW(label_code):
        """Map MAFW emotion names to the seven shared classes."""
        mapping = {
            "neutral": 0,
            "surprise": 6,
            "fear": 4,
            "sadness": 2,
            "happiness": 1,
            "disgust": 5,
            "anger": 3,
            "helplessness": 2,
            "anxiety": 4,
            "disappointment": 2,
            "contempt": 5,
        }
        return mapping.get(label_code, -1)

    @staticmethod
    def map_DFEW(label_code):
        """Convert the one-based DFEW emotion codes to shared class IDs."""
        mapping = {
            1: 1,
            2: 2,
            3: 0,
            4: 3,
            5: 6,
            6: 5,
            7: 4,
        }
        return mapping.get(label_code, -1)
