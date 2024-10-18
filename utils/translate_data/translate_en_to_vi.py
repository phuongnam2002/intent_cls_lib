import re
import torch
from nltk.tokenize import sent_tokenize
from tqdm import tqdm
from transformers import MBartForConditionalGeneration, MBart50TokenizerFast

from utils.io import load_jsonl, write_jsonl


def preprocessing_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)

    return text


def translate_en_to_vi(data: list[dict], save_path: str) -> None:
    vi_data = []
    for metadata in tqdm(data):
        text = metadata['text']
        label = metadata['label']

        sentences = sent_tokenize(text)

        vi_text = []

        for sentence in sentences:
            model_inputs = tokenizer(sentence, return_tensors="pt").to(device)

            generated_tokens = model.generate(
                **model_inputs,
                forced_bos_token_id=tokenizer.lang_code_to_id["vi_VN"]
            )

            vi_text.append(tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0])

        vi_text = ' '.join(vi_text)

        result = {
            'text': vi_text,
            'label': label
        }

        vi_data.append(result)

    write_jsonl(file_path=save_path, data=vi_data)


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f'Running on {device}')

    model = MBartForConditionalGeneration.from_pretrained("SnypzZz/Llama2-13b-Language-translate")
    tokenizer = MBart50TokenizerFast.from_pretrained("SnypzZz/Llama2-13b-Language-translate", src_lang="en_XX")

    model.to(device)

    data = load_jsonl('/data/clean_data/jigsaw/normal.jsonl')
    save_path = '/data/clean_data/jigsaw/vi_normal.jsonl'

    translate_en_to_vi(data, save_path)
