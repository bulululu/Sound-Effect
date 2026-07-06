from __future__ import annotations

import json
import os
import urllib.request
import uuid
from pathlib import Path


class RemoteUploader:
    endpoint = "http://creative-master-api.tiktok-row.org"
    cdn_prefix_sg = "https://sf-tk-sg.ibytedtos.com/obj/"

    def upload_video(self, path: Path) -> tuple[str | None, str | None]:
        tos_url = self.upload_to_sg(path)
        return tos_url, self.transfer_vid(tos_url)

    def upload_to_sg(self, path: Path) -> str:
        try:
            import requests

            with path.open("rb") as file_obj:
                response = requests.post(
                    f"{self.endpoint}/mid_platform/upload_to_tos",
                    files={"file": (uuid.uuid4().hex, file_obj.read())},
                    timeout=600,
                )
            response.raise_for_status()
            data = response.json()
            return self.cdn_prefix_sg + data["data"]
        except ImportError:
            pass

        boundary = f"----sfx-agent-{uuid.uuid4().hex}"
        filename = uuid.uuid4().hex
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode("utf-8") + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode("utf-8")
        request = urllib.request.Request(
            f"{self.endpoint}/mid_platform/upload_to_tos",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            data = json.loads(response.read().decode("utf-8"))
        return self.cdn_prefix_sg + data["data"]

    def transfer_vid(self, url: str) -> str | None:
        idc = "maliva" if os.getenv("TCE_INTERNAL_IDC") in {"Aliyun_VA", "maliva"} else "sg1"
        payload = {
            "Psm": "ad.cc.caster_rpc",
            "Method": "TransferVid",
            "RequestJson": json.dumps({"vid": "", "needTranscoding": True, "url": url}),
            "Idc": idc,
            "Env": "prod",
            "RpcTimeoutMS": 120000,
        }
        request = urllib.request.Request(
            f"{self.endpoint}/generic_call",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            outer = json.loads(response.read().decode("utf-8"))
        inner = json.loads(outer.get("data") or "{}")
        return inner.get("result")
