import platform
import requests
import uuid
import base64
import json
import os
import platform
import sys
import bytedtos
from retrying import retry
from dataclasses import dataclass
from typing import Dict, Optional
from bytedenv.idc import DC_SG1, DC_MALIVA
from dataclasses_json import DataClassJsonMixin
from dataclasses_json.core import Json

import euler
euler.install_thrift_import_hook()

if platform.system() != "Darwin":
    url_endpoint = "http://creative-master-api.tiktok-row.org"
else:
    url_endpoint = "http://creative-master-api.tiktok-row.org"

CDN_PREFIX_SG = "https://sf-tk-sg.ibytedtos.com/obj/"
CDN_PREFIX_VA = "https://sf16-muse-va.ibytedtos.com/obj/"
url_generic_call = f"{url_endpoint}/generic_call"

def upload_to_sg(path):
    with open(path, 'rb') as rf:
        content = rf.read()
    url = f"{url_endpoint}/mid_platform/upload_to_tos"
    form = {}
    form["file"] = (uuid.uuid4().hex, content)
    response = requests.post(url, files=form, timeout=600)
    result = response.json()
    tos_url = CDN_PREFIX_SG + result["data"]
    print(f"tos_url: {tos_url}")
    return tos_url

@dataclass
class GenericCallReq(DataClassJsonMixin):
    Psm: str
    Method: str
    RequestJson: str
    Cluster: str = None
    Idc: str = None
    Env: str = None
    ConnectTimeoutMS: int = None
    RpcTimeoutMS: int = None
    NoCache: bool = None

    def format_dict(self, encode_json=False) -> Dict[str, Json]:
        with_none_dict = self.to_dict(encode_json)
        non_none_dict = {k: v for k, v in with_none_dict.items() if v is not None}
        return non_none_dict


@dataclass
class GenericCallData(DataClassJsonMixin):
    code: int
    msg: str
    data: str

    def parse(self) -> Optional[Dict]:
        if not self.data:
            print(f"generic err: {self.msg}, code: {self.code}")
            return None
        try:
            return json.loads(self.data)
        except:
            print(
                f"invalid generic result: {self.data},msg: {self.msg}, code: {self.code}"
            )
            return None

def send_request(
    psm: str,
    method: str,
    request_dict: dict,
    idc: str = DC_SG1,
    env: str = "prod",
    timeout: int = 60,
) -> dict:
    if os.getenv('TCE_INTERNAL_IDC') == 'Aliyun_VA' or os.getenv('TCE_INTERNAL_IDC') == 'maliva':
        idc = DC_MALIVA
    else:
        idc = DC_SG1
    req = GenericCallReq(
        Psm=psm,
        Method=method,
        RequestJson=json.dumps(request_dict),
        Idc=idc,
        Env=env,
        RpcTimeoutMS=timeout * 1000,
    )
    response = requests.post(
        url=url_generic_call, json=req.format_dict(), timeout=timeout
    )
    log_id = response.headers["X-TT-LOGID"]
    if sys.gettrace():
        print(f"{log_id}")
    data = GenericCallData.from_dict(response.json())
    return data.parse()

@retry(stop_max_attempt_number=3)
def transfer_vid(url: str) -> str:
    psm = "ad.cc.caster_rpc"
    method = "TransferVid"
    request_dict = {
        "vid": "",
        "needTranscoding": True,
        "url": url,
    }
    result = send_request(psm, method, request_dict, timeout=60 * 2)
    if not result or "result" not in result:
        print(f"视频转换失败 {url}: {result}")  # 使用logger而非print
        raise Exception(f"视频转换失败 {url}: {result}")  # 抛出异常让retry装饰器处理重试
    vid = result.get("result")
    return vid

def upload_from_local(path):
    url = upload_to_sg(path)
    vid = transfer_vid(url)
    import time
    time.sleep(30)
    return vid

def upload_from_local2(path):
    # if os.getenv('TCE_INTERNAL_IDC') == 'Aliyun_VA' or os.getenv('TCE_INTERNAL_IDC') == 'maliva':
    #     url = save_video_url_to_tos(path, f"{time.time()}_{os.path.basename(path)}")
    #     print(f"tos_url: {url}")
    # else:
    url = upload_to_sg(path)
    vid = transfer_vid(url)
    # import time
    # time.sleep()
    return vid

if __name__ == '__main__':
    url = 'https://sf16-muse-va.ibytedtos.com/obj/ad-creative/omniserve_assets/videos/a190418e-03f3-4a88-8195-6ac01feb7385/task_a3117a66-e3f8-4780-b0af-6f85a979b7cd.mp4'
    print(transfer_vid(url))