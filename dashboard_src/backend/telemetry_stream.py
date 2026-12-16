"""Publish the latest dash frame at up to 20 Hz when a display is listening."""
import asyncio
from time import monotonic

from fastapi import WebSocket, WebSocketDisconnect

SAMPLE_INTERVAL = 0.05
HEARTBEAT_INTERVAL = 1.0


class TelemetryStream:
    def __init__(self, source, simulation):
        self.source = source
        self.simulation = simulation
        self.started = monotonic()
        self.listeners = set()
        self.task = None

    def snapshot(self):
        elapsed = monotonic() - self.started
        reading = self.source.read(elapsed)
        if reading:
            if "analog_temp" not in reading and "digital_temp" not in reading:
                reading["analog_temp"] = reading["digital_temp"] = reading.get("coolant")
            if reading.get("left_turn") or reading.get("right_turn"):
                reading["turn_lit"] = reading.get("turn_pulses", False) or elapsed % 0.8 < 0.4
        return {"simulation": self.simulation, "reading": reading}

    async def _sample(self):
        previous = None
        last_sent = 0
        while self.listeners:
            tick = monotonic()
            frame = self.snapshot() if self.simulation else await asyncio.to_thread(self.snapshot)
            if frame != previous or tick - last_sent >= HEARTBEAT_INTERVAL:
                for queue in self.listeners:
                    if queue.full():
                        queue.get_nowait()
                    queue.put_nowait(frame)
                previous = frame
                last_sent = tick
            await asyncio.sleep(max(0, SAMPLE_INTERVAL - (monotonic() - tick)))

    @staticmethod
    async def _wait_for_disconnect(socket):
        # This endpoint only sends data. Close if a client tries to send a message.
        if (await socket.receive())["type"] != "websocket.disconnect":
            await socket.close(code=1008)

    async def stream(self, socket: WebSocket):
        host = socket.headers.get("host")
        if not host or socket.headers.get("origin") not in {f"http://{host}", f"https://{host}"}:
            await socket.close(code=1008)
            return

        await socket.accept()
        queue = asyncio.Queue(maxsize=1)
        self.listeners.add(queue)
        disconnected = asyncio.create_task(self._wait_for_disconnect(socket))
        try:
            # A reconnect gets a fresh snapshot even if another display is already listening.
            frame = self.snapshot() if self.simulation else await asyncio.to_thread(self.snapshot)
            if queue.empty():
                queue.put_nowait(frame)
            if self.task is None or self.task.done():
                self.task = asyncio.create_task(self._sample())
            while not disconnected.done():
                update = asyncio.create_task(queue.get())
                try:
                    await asyncio.wait((disconnected, update), return_when=asyncio.FIRST_COMPLETED)
                    if disconnected.done():
                        break
                    await asyncio.wait_for(socket.send_json(update.result()), timeout=2)
                finally:
                    if not update.done():
                        update.cancel()
                    await asyncio.gather(update, return_exceptions=True)
        except (WebSocketDisconnect, OSError):
            pass
        except TimeoutError:
            await socket.close(code=1011)
        finally:
            self.listeners.discard(queue)
            disconnected.cancel()
            await asyncio.gather(disconnected, return_exceptions=True)
