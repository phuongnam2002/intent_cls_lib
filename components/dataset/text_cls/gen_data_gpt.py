import os
import time
import json
import torch
import argparse
from tqdm import tqdm
from openai import OpenAI
from multiprocessing import Pool

from utils.io import load_jsonl


def write_data_to_file(args):
    index, document = args
    response = None

    for i in range(10):
        try:
            response = get_answer(document)
            break
        except:
            time.sleep(5)

    if response:
        metadata = {
            'text': response,
            'label': 'TOXIC'
        }

        if not os.path.exists('data/text_cls/gen_gpt'):
            os.mkdir('data/text_cls/gen_gpt')

        with open(f'data/text_cls/gen_gpt/{index}.json', 'a', encoding='utf-8') as file:
            file.write(json.dumps(metadata, ensure_ascii=False, indent=4) + '\n')


def get_answer(document):
    prompt = f"""Bạn hãy đưa ra một văn bản trái nghĩa hoặc sai nghĩa với đoạn văn được cho dưới đây.
                 Đoạn văn: {document}.
                 AI Response:
            """

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": prompt},
        ],
        temperature=1.0,
        top_p=1.0,
    )
    answer = response.choices[0].message.content

    return answer


def main(documents):
    documents = [(id, doc) for id, doc in enumerate(documents)]

    with Pool(processes=5) as p:
        max_iteration = len(documents)
        with tqdm(total=max_iteration) as pbar:
            for _ in p.imap_unordered(write_data_to_file, documents):
                pbar.update()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--jsonl_path', default='/home/namdp/namdp/data/text_cls/benchmark/benchmark.jsonl', type=str)

    args = parser.parse_args()
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f'Running on {args.device}')

    documents = load_jsonl(args.jsonl_path)
    documents = [metadata['text'] for metadata in documents]

    print(f'Number of Documents: {len(documents)}')

    client = OpenAI(api_key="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")

    main(documents)
