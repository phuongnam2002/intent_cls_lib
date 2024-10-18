import google.generativeai as genai
import pandas as pd
import random

from utils.io import write_json


def process_generated_text(text: str) -> list[dict[str, str]]:
    lines = text.splitlines()
    list_generated_texts = []

    current_question = None
    current_intent = None

    for line in lines:
        line = line.strip()

        if line.startswith("question:"):
            current_question = line.replace("question:", "").strip()
        elif line.startswith("intent:"):
            current_intent = line.replace("intent:", "").strip()
            if current_question and current_intent:
                list_generated_texts.append({
                    "question": current_question,
                    "intent": current_intent
                })
                current_question = None
                current_intent = None

    return list_generated_texts


genai.configure(api_key='AIzaSyBhwyfGISGmqYYJVeDbRNaZPcjfSd1bvOg')

model = genai.GenerativeModel('gemini-1.5-flash')

ACCOUNT_BANNED_LOGIN_FAILED = pd.read_json('/home/namdp/intent_cls/data/raw_intent/account_banned_login_failed.json')
ASK_WORK_TIME = pd.read_json('/home/namdp/intent_cls/data/raw_intent/ask_work_time.json')
ERR_TRANSACTION = pd.read_json('/home/namdp/intent_cls/data/raw_intent/err_transaction.json')
LOGIN_GAME_ERROR = pd.read_json('/home/namdp/intent_cls/data/raw_intent/login_game_error.json')
REQUEST_RESET_PASSWORD = pd.read_json('/home/namdp/intent_cls/data/raw_intent/request_reset_password.json')
UPDATE_ACCOUNT_INFO = pd.read_json('/home/namdp/intent_cls/data/raw_intent/update_account_info.json')

intent = []

while True:
    q1 = LOGIN_GAME_ERROR['question'][random.randint(0, len(LOGIN_GAME_ERROR) - 1)]
    q2 = ACCOUNT_BANNED_LOGIN_FAILED['question'][random.randint(0, len(ACCOUNT_BANNED_LOGIN_FAILED) - 1)]
    q3 = REQUEST_RESET_PASSWORD['question'][random.randint(0, len(REQUEST_RESET_PASSWORD) - 1)]
    q4 = UPDATE_ACCOUNT_INFO['question'][random.randint(0, len(UPDATE_ACCOUNT_INFO) - 1)]
    q5 = ERR_TRANSACTION['question'][random.randint(0, len(ERR_TRANSACTION) - 1)]
    q6 = ASK_WORK_TIME['question'][random.randint(0, len(ASK_WORK_TIME) - 1)]

    example = """Câu hỏi: {q1}
        Ý định: LOGIN_GAME_ERROR

        Câu hỏi: {q2}
        Ý định: ACCOUNT_BANNED_LOGIN_FAILED

        Câu hỏi: {q3}
        Ý định: REQUEST_RESET_PASSWORD

        Câu hỏi: {q4}
        Ý định: UPDATE_ACCOUNT_INFO

        Câu hỏi: {q5}
        Ý định: ERR_TRANSACTION

        Câu hỏi: {q6}
        Ý định: ASK_WORK_TIME"""
    example = example.format(q1=q1, q2=q2, q3=q3, q4=q4, q5=q5, q6=q6)
    prompt = """Bạn là một trợ lý ảo AI rất giỏi trong việc nhận biết ý định của các câu hỏi khác nhau. Bạn đang đào tạo ai đó cách xác định ý định của mọi người từ những gì họ đã nói. Bạn cố gắng hỗ trợ người dùng bằng cách đưa cho họ nhiều câu hỏi thực hành nhận biết ý định với nhiều độ khó khác nhau.

        Các câu hỏi mà bạn tạo ra phải có 1 trong các ý định sau:
        LOGIN_GAME_ERROR: Trường hợp khách hàng báo lỗi đăng nhập nhưng không nêu rõ lý do.
        ACCOUNT_BANNED_LOGIN_FAILED: Trường hợp khách hàng báo lỗi đăng nhập và có lý do cụ thể như: bị khóa, ban nick; bị lag, crash game; bị lỗi game, bị lag mạng; bị màn hình xanh, màn hình đen; bị dừng chỗ vào server, chỗ đăng nhập, chỗ thông báo; bị lỗi mất kết nối, các lỗi kỹ thuật liên quan đêến điện thoại, app hay điện thoại chơi game không được. 
        REQUEST_RESET_PASSWORD: Trường hợp khách hàng báo quên mật khẩu, hoặc khách hàng không đăng nhập đựợc do mật khẩu (quên, mất, nhập sai).
        UPDATE_ACCOUNT_INFO: Các trường hợp liên quan đến việc bổ sung, thay mới hay cập nhật thông tin liên kết với tài khoản như email, số điện thoại.
        ERR_TRANSACTION: Lỗi nạp tiền thông qua việc chuyển khoản ngân hàng và các ví điện tử (MoMo, ZaloPay, VNPAY, VTCPay, Google Wallet, Apple Pay) vào web ONG. Lỗi nạp tiền qua thẻ VCoin hoặc thẻ Gate vào web ONG. Lỗi giao dịch khi mua hàng bằng ONG (Giao dịch trên trang chủ Vplay).
        ASK_WORK_TIME: Câu hỏi về thời gian làm việc của bộ phận CSKH, thời gian trả lời email, thời gian có thể gọi điện thoại yêu cầu hỗ trợ. Hỏi liên quan đến CSKH, liên quan đến mail, liên quan đến gọi điện thoại
        ### Ví dụ về việc tạo câu hỏi:
        {example}

        Dưới đây là một số yêu cầu bạn cần phải tuân theo:
        - Câu hỏi và các tùy chọn phải bằng tiếng Việt.
        - Các câu hỏi phải luôn có duy nhất 1 ý định cụ thể.
        - Ý định của câu hỏi phải xuất phát từ danh sách các ý định trên.
        - Cố gắng đa dạng câu hỏi để tránh trường hợp bị lặp lại, đồng thời tăng độ phức tạp của câu hỏi cho mỗi ý định để người dùng có thể thực hành tốt hơn:
            + Ngôn ngữ đa dạng: Sử dụng nhiều cách diễn đạt khác nhau với cùng một ý.
            + Tình huống thực tế: Tạo các tình huống gần gũi với người chơi.
            + Độ khó: Tập trung vào các câu hỏi có độ khó cao, dễ gây nhầm lẫn.
            + Độ dài: Tạo các câu hỏi có độ dài lớn hơn 30 từ và cung cấp nhiều thông tin.
        - Luôn trả về danh sách theo định dạng sau mà không giải thích gì thêm:
            question: [CÂU HỎI]
            intent: [Ý ĐỊNH]
        """
    prompt = prompt.format(example=example)
    response = model.generate_content(prompt)

    list_generated_answer = process_generated_text(response.text)

    print(list_generated_answer)

    for metadata in list_generated_answer:
        intent.append(metadata)

    write_json(file_path='data/gen_gemma/data_v6.json', data=intent)
