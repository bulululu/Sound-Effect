import os
import json
import requests
import base64
import openai
from ability.card_prompt import CARD_PROMPT
# OPENAI_API_KEY = os.environ['OPENAI_API_KEY']

OPENAI_API_KEY = "Xc94U5dS2509IPiIZ6D60dDPrJybiKIi_GPT_AK"
BASE_URL = "https://gpt-i18n.byteintl.net/gpt/openapi/online/multimodal/crawl"
API_VERSION = "2024-03-01-preview"
MODEL_NAME = "gpt-5.4-mini-2026-03-17"

class GPT5_API:
    def __init__(self, api_key=OPENAI_API_KEY, base_url=BASE_URL, api_version=API_VERSION, model_name=MODEL_NAME):
        # base_url = "https://search-va.byteintl.net/gpt/openapi/online/v2/crawl"
        # api_version = "2024-03-01-preview"
        # ak = OPENAI_API_KEY
        self.client = openai.AzureOpenAI(
            azure_endpoint=base_url,
            api_version=api_version,
            api_key=api_key,
            # default_headers={"X-TT-LOGID": "${your_logid}"}
        )
        self.max_tokens = 4000
        self.model_name = model_name

    def __call__(self, prompt, image_url):
        completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }],
        )

        result_json = json.loads(completion.model_dump_json())
        result = result_json['choices'][0]['message']['content']
        return result

if __name__ == "__main__":
    gpt = GPT5_API()
    image_url = "https://p16-lp-sg.ibyteimg.com/tos-alisg-i-375lmtcpo0-sg/2802b71994fb4abbad77d0d16ac35ff5~tplv-375lmtcpo0-image.png"
    print(gpt(CARD_PROMPT, image_url))
