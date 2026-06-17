import json

input_file = "/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_insertion_rejection_final/iemocap_followup_thinker_acoustic_validated_minimal_fixed.jsonl"
train_file = "/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_insertion_rejection_final/iemocap_train_fixed.jsonl"
test_file = "/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_insertion_rejection_final/iemocap_test_removal.jsonl"

with open(input_file, "r", encoding="utf-8") as fin, \
     open(train_file, "w", encoding="utf-8") as ftrain, \
     open(test_file, "w", encoding="utf-8") as ftest:

    for line in fin:
        if not line.strip():
            continue

        row = json.loads(line)
        row_id = row.get("id", "")

        if row_id.startswith("Ses05"):
            ftest.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            ftrain.write(json.dumps(row, ensure_ascii=False) + "\n")