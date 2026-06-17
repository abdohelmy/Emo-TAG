class UnifiedEmotionConfig:
    """
    Central Source of Truth for Emotion Labels.
    Maps: 0=Neutral, 1=Happy, 2=Sad, 3=Angry, 4=Fear, 5=Disgust, 6=Surprise
    """
    # The Target Integer Map
    LABEL_MAP = {
        'neutral': 0,
        'happy': 1,
        'sad': 2,
        'angry': 3,
        'fear': 4,
        'disgust': 5,
        'surprise': 6
    }
    
    # Reverse map for display
    ID_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}

    @staticmethod
    def map_meld(label):
        """MELD: 'joy' -> happy"""
        label = label.lower()
        if label == 'joy': return 1
        if label == 'sadness': return 2
        if label == 'anger': return 3

        return UnifiedEmotionConfig.LABEL_MAP.get(label, -1)

    @staticmethod
    def map_iemocap(label):
        """IEMOCAP: 'exc'->happy, 'fru'->ignore (or anger)"""
        # Map abbreviations to standard keys
        mapping = {
            'neu': 0,
            'hap': 1,
            'exc': 1, # Merge Excitement -> Happy
            'sad': 2,
            'ang': 3,
            'fru': 3, # Frustration (Ignore or map to 3 if you prefer)
            'fea': 4,
            'dis': 5,
            'sur': 6,
            'oth': -1,
            'xxx': -1
        }
        return mapping.get(label, -1)
    @staticmethod
    def map_MER(label):
        # Map abbreviations to standard keys
        mapping = {
        'neutral': 0,
        'surprise': 1,
        'worried': 2, # => fear
        'sad': 3,
        'happy': 4,
        'disgust': 5,
        'angry': 6
        }
        return mapping.get(label, -1)

    @staticmethod
    def map_ravdess(label_code):
        """RAVDESS: 02(Calm)->Neutral"""
        # label_code is string '01', '02', etc.
        mapping = {
            '01': 0, # Neutral
            '02': 0, # Calm -> Neutral
            '03': 1, # Happy
            '04': 2, # Sad
            '05': 3, # Angry
            '06': 4, # Fear
            '07': 5, # Disgust
            '08': 6  # Surprise
        }
        return mapping.get(label_code, -1)

    @staticmethod
    def map_msp_podcast(label):
        """MSP: 'Contempt' -> Ignore"""
        label = str(label).lower()
        mapping = {
            'neutral': 0,
            'happiness': 1, 'happy': 1,
            'sadness': 2,   'sad': 2,
            'anger': 3,     'angry': 3,
            'confused' : 6, # Map Confused -> Surprise
            'depressed': 2,  # Map Depressed -> Sad
            'disappointed': 2, # Map Disappointed -> Sad
            'excited': 1,  # Map Excited -> Happy
            'annoyed': 3,   # Map Annoyed -> Angry
            'amused': 1,    # Map Amused -> Happy
            'concerned': 4,  # Map Concerned -> Fear
            'frustrated': 3, # Map Frustrated -> Angry
            'fear': 4,
            'disgust': 5,
            'surprise': 6,
            'contempt': 5, # Ignore
            'other': -1
        }
        return mapping.get(label, -1)
    @staticmethod
    def map_MAFW(label_code):
        """MAFW: 02(Calm)->Neutral"""
        mapping = {
        'neutral': 0,
        'surprise': 6,
        'fear': 4, # => fear
        'sadness': 2,
        'happiness': 1,
        'disgust': 5,
        'anger': 3,
        'helplessness': 2, # map to sadness
        'anxiety': 4, # map to fear
        'disappointment': 2, # map to sadness
        'contempt': 5, # map to disgust
        }
        return mapping.get(label_code, -1)
    @staticmethod
    def map_DFEW(label_code):
        """
        DFEW: 1-Happy, 2-Sad, 3-Neutral, 4-Angry, 5-Surprise, 6-Disgust, 7-Fear
        Target: Neutral=0, Happy=1, Sad=2, Angry=3, Fear=4, Disgust=5, Surprise=6
        """
        mapping = {
            # Standard DFEW Integers
            1: 1, # Happy -> Happy
            2: 2, # Sad -> Sad
            3: 0, # Neutral -> Neutral
            4: 3, # Angry -> Angry
            5: 6, # Surprise -> Surprise
            6: 5, # Disgust -> Disgust
            7: 4, # Fear -> Fear
            
            # String variants (just in case your CSV is pre-processed)
            # 'happiness': 1,
            # 'sadness': 2,
            # 'neutral': 0,
            # 'anger': 3,
            # 'surprise': 6,
            # 'disgust': 5,
            # 'fear': 4
        }
        return mapping.get(label_code, -1)