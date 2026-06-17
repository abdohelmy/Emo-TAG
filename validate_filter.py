import json

input_path = "/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_insertion_rejection_final/iemocap_train_fixed.jsonl"
output_path = "/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_insertion_rejection_final/iemocap_train_fixed_filtered.jsonl"

kept = 0
removed = 0

with open(input_path, "r", encoding="utf-8") as fin, \
     open(output_path, "w", encoding="utf-8") as fout:
    
    for line in fin:
        if not line.strip():
            continue

        record = json.loads(line)

        if record.get("has_validated_target") is False:
            removed += 1
            continue

        fout.write(json.dumps(record, ensure_ascii=False) + "\n")
        kept += 1

print(f"Kept: {kept}")
print(f"Removed: {removed}")