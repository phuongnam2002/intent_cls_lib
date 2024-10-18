import re


def preprocessing(text):
    text = text.strip()
    text = text.replace('\n', ' ')

    # remove duplicate space
    text = re.sub(r"\s+", " ", text)
    return text
