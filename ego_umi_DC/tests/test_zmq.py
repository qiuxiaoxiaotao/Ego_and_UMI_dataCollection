"""Local TCP integration using ephemeral PUB ports, never real camera endpoints."""
from dataclasses import replace
from pathlib import Path
import struct
import sys
import time
import unittest

import rerun as rr
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ego_umi_DC.config import Config, load_config
from ego_umi_DC.transport import ZmqSource, PacketBuffer
from ego_umi_DC.blueprint import build_blueprint
from ego_umi_DC.visualizer import Visualizer, placeholder


class ZmqIntegration(unittest.TestCase):
    def test_three_publishers_reach_rerun_and_bad_packet_does_not_stop_receiver(self):
        rr.set_strict_mode(True)
        context = zmq.Context()
        publishers = []
        source = None
        stream = rr.RecordingStream("ego_umi_DC_test")
        memory = stream.memory_recording()
        try:
            base = load_config()
            devices = []
            for device in base.devices:
                sockets = []
                endpoints = []
                for _ in range(2):
                    sock = context.socket(zmq.PUB)
                    sock.setsockopt(zmq.LINGER, 0)
                    port = sock.bind_to_random_port('tcp://127.0.0.1')
                    sockets.append(sock)
                    endpoints.append(f'tcp://127.0.0.1:{port}')
                    publishers.append(sock)
                devices.append(replace(device, pose_endpoint=endpoints[0], image_endpoint=endpoints[1]))
            config = Config(tuple(devices), base.settings)
            stream.send_blueprint(build_blueprint(config))
            view = Visualizer(config, stream)
            buffer = PacketBuffer(devices, config.settings.queue_capacity)
            start = time.monotonic()
            source = ZmqSource(config, buffer, start)
            source.start()
            jpeg = placeholder('TCP INTEGRATION')
            deadline = start + 3
            while time.monotonic() < deadline:
                elapsed = time.monotonic() - start
                for i, device in enumerate(devices):
                    timestamp = 1000*(i+1)+elapsed
                    publishers[2*i+1].send_multipart([struct.pack('<d', timestamp), jpeg, jpeg])
                    publishers[2*i].send(f'{timestamp:.6f} 1 2 3 0 0 0 1'.encode())
                    publishers[2*i].send(b'bad pose')
                time.sleep(.04)
                for packet in buffer.drain():
                    view.process(packet)
                if all(s.last_position is not None for s in view.states.values()) and buffer.snapshot()[1]:
                    break
            self.assertIsNone(source.failure)
            self.assertTrue(all(s.last_position is not None for s in view.states.values()))
            self.assertGreaterEqual(view.metrics['image_pairs_displayed'], 3)
            self.assertGreaterEqual(view.metrics['poses_displayed'], 3)
            self.assertTrue(buffer.snapshot()[1])
            stream.flush()
            self.assertGreater(memory.num_msgs(), 0)
            self.assertGreater(len(memory.drain_as_bytes()), 1000)
        finally:
            if source is not None:
                source.close()
            for sock in publishers:
                sock.close(linger=0)
            context.term()
            stream.disconnect()


if __name__ == '__main__':
    unittest.main()
