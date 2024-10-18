from glob import glob

from utils.io import load_json, write_json, load_jsonl

# files = glob(pathname='/home/namdp/intent_cls/data/gen_gemma/*.json')
#
# data = []
#
# for file in files:
#     x = load_json(file_path=file)
#
#     data.extend(x)
#
# files = glob(pathname='/home/namdp/intent_cls/data/raw_intent/*.json')
#
# for file in files:
#     x = load_json(file_path=file)
#
#     data.extend(x)
#
# print(len(data))
#
# write_json(file_path='data/train/total.json', data=data)

data = load_json('data/train/data.json')

# ablf = []
# awt = []
# etj = []
# lge = []
# rrp = []
# uai = []
# other = []
#
# train = []
#
# for x in data:
#     if x['intent'] == "ACCOUNT_BANNED_LOGIN_FAILED":
#         ablf.append(x)
#     elif x['intent'] == "ASK_WORK_TIME":
#         awt.append(x)
#     elif x['intent'] == "ERR_TRANSACTION":
#         etj.append(x)
#     elif x['intent'] == "LOGIN_GAME_ERROR":
#         lge.append(x)
#     elif x['intent'] == "REQUEST_RESET_PASSWORD":
#         rrp.append(x)
#     elif x['intent'] == "UPDATE_ACCOUNT_INFO":
#         uai.append(x)
#     elif x['intent'] == "OTHER":
#         other.append(x)
#
# for account, ask, err, login, request, update, oth in zip(ablf, awt, etj, lge, rrp, uai, other):
#     train.append(account)
#     train.append(ask)
#     train.append(err)
#     train.append(login)
#     train.append(request)
#     train.append(update)
#     train.append(oth)
#
# min_len = min(len(x) for x in [ablf, awt, etj, lge, rrp, uai, other])
#
# train.extend(ablf[min_len:])
# train.extend(awt[min_len:])
# train.extend(etj[min_len:])
# train.extend(lge[min_len:])
# train.extend(rrp[min_len:])
# train.extend(uai[min_len:])
# train.extend(other[min_len:])
#
# print(len(train))
#
# print(train[:7])
#
# write_json(file_path='data/train/data.json', data=train)

in_domain, out_domain = [], []

for metadata in data:
    ques = metadata['question']
    intent = metadata['intent']

    if intent == "OTHER":
        result = {
            'question': ques,
            'intent': 'OUT_DOMAIN'
        }

        out_domain.append(result)
    else:
        result = {
            'question': ques,
            'intent': 'IN_DOMAIN'
        }

        in_domain.append(result)

other = load_json(file_path='/home/namdp/intent_cls/data/gen_gemma/other.json')

out_domain.extend([{'question': x['text'], 'intent': 'OUT_DOMAIN'} for x in other])

min_len = min(len(out_domain), len(in_domain))

print(min_len)

final_data = []

for x, y in zip(in_domain, out_domain):
    final_data.append(x)
    final_data.append(y)

final_data.extend([x for x in in_domain[min_len:]])
final_data.extend([x for x in out_domain[min_len:]])

print(len(final_data))

write_json(file_path='data/train/data_binary.json', data=final_data)

# bm_m8 = load_json('/home/namdp/intent_cls/data/benchmark/bm_m8.json')
# bm_six = []
#
# for x in bm_m8:
#     if x['intent'] == "OTHER":
#         continue
#
#     bm_six.append(x)
#
# write_json(file_path='bm_six.json', data=bm_six)
