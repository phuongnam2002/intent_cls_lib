from glob import glob
from tqdm import tqdm

from utils.io import load_jsonl, write_jsonl

if __name__ == '__main__':
    folders = glob(pathname='data/clean_data/*')

    data = []

    for folder in tqdm(folders):
        name_dataset = folder.split('/')[-1]
        files = glob(pathname=f'{folder}/*.jsonl')

        if name_dataset in ['fnvd', 'vfnd']:
            for file in files:
                cur_data = load_jsonl(file_path=file)
                for metadata in cur_data:
                    result = {
                        'text': metadata['text'],
                        'label': "TOXIC" if metadata['label'] == 1 else "NORMAL"
                    }
                    data.append(result)
        else:
            for file in files:
                type_file = file.split('/')[-1].split('.')[0]

                if type_file in ['vi_normal', 'vi_toxic']:
                    cur_data = load_jsonl(file_path=file)
                    for metadata in cur_data:
                        result = {
                            'text': metadata['text'],
                            'label': "TOXIC" if metadata['label'] == 1 or metadata['label'] == "TOXIC" else "NORMAL"
                        }
                        data.append(result)

    toxic = [metadata for metadata in data if metadata['label'] == "TOXIC"]
    normal = [metadata for metadata in data if metadata['label'] == "NORMAL"]

    min_len = min(len(toxic), len(normal))

    toxic = toxic[:min_len]
    normal = normal[:min_len]

    final_data = []

    for tox, nor in zip(toxic, normal):
        final_data.append(tox)
        final_data.append(nor)

    print(f'Number of training samples: {len(final_data)}')
    write_jsonl(file_path='data/train/data.jsonl', data=final_data)
