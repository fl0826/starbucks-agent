"""在工作站局域网地址上转发下单页面和相机页面。"""

import asyncio
import os
from functools import partial
from urllib.parse import urlsplit


async def copy_stream(reader, writer):
    while data := await reader.read(64 * 1024):
        writer.write(data)
        await writer.drain()
    if not writer.is_closing():
        writer.write_eof()


async def forward(client, downstream, host, port):
    upstream = None
    tasks = []
    try:
        source, upstream = await asyncio.wait_for(asyncio.open_connection(host, port), 5)
        tasks = [asyncio.create_task(copy_stream(client, upstream)),
                 asyncio.create_task(copy_stream(source, downstream))]
        await asyncio.gather(*tasks)
    except (OSError, asyncio.TimeoutError):
        pass  # 浏览器切换页面或后端暂时离线，仅关闭本次连接。
    finally:
        downstream.close()
        if upstream is not None:
            upstream.close()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def main():
    lan_ip = os.environ.get("COFFEE_LAN_IP", "192.168.31.122")
    agent_port = int(os.environ.get("COFFEE_AGENT_PORT", "18765"))
    camera = urlsplit(os.environ.get("COFFEE_CAMERA_URL", "http://192.168.0.11:8003"))

    connections = set()

    def accept(host, port, reader, writer):
        task = asyncio.create_task(forward(reader, writer, host, port))
        connections.add(task)
        task.add_done_callback(connections.discard)

    async with await asyncio.start_server(partial(accept, "127.0.0.1", agent_port), lan_ip, agent_port) as orders:
        async with await asyncio.start_server(partial(accept, camera.hostname, camera.port or 80), lan_ip, 18763) as preview:
            print(f"LAN Agent http://{lan_ip}:{agent_port}/  Camera http://{lan_ip}:18763/", flush=True)
            await asyncio.gather(orders.serve_forever(), preview.serve_forever())


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
