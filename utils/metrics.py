from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def accuracy(predicts: list[str], ground_truths: list[str]) -> float:
    score = accuracy_score(predicts, ground_truths)

    return score


def f1(predicts: list[str], ground_truths: list[str]) -> float:
    score = f1_score(predicts, ground_truths)

    return score


def precision(predicts: list[str], ground_truths: list[str]) -> float:
    score = precision_score(predicts, ground_truths)

    return score


def recall(predicts: list[str], ground_truths: list[str]) -> float:
    score = recall_score(predicts, ground_truths)

    return score
