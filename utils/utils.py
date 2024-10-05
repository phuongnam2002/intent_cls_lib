from datasets import DatasetDict


def get_label_list(
        raw_dataset: DatasetDict,
        split: str = "train"
) -> list[str]:
    if isinstance(raw_dataset[split]["label"][0], list):
        label_list = [label for sample in raw_dataset[split]["label"] for label in sample]
        label_list = list(set(label_list))
    else:
        label_list = raw_dataset[split].unique("label")

    label_list = [str(label) for label in label_list]
    return label_list
