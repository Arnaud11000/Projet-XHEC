from sklearn.model_selection import train_test_split
import json

with open("./data/synthetic_dataset_fullversion.json", mode="r", encoding="utf-8") as file:
    dataset = json.load(file)

validation_set, test_set = train_test_split(
    dataset,
    test_size=1/3,
    random_state=42
)

with open("./data/validation_dataset.json", "w", encoding="utf-8") as file:
    json.dump(validation_set, file, indent=4, ensure_ascii=False)

with open("./data/test_set.json", "w", encoding="utf-8") as file:
    json.dump(test_set, file, indent=4, ensure_ascii=False)

print("Validation size:", len(validation_set))
print("Test size:", len(test_set))