"""Offline tests of native frame transport, world epochs, and pre-IMU preview."""
from pathlib import Path
import json
import shlex
import subprocess
import tempfile
import time
import unittest

import cv2
import numpy as np
import zmq


class NativeBoardTests(unittest.TestCase):
    def test_full_resolution_on_demand_and_reconnect(self):
        with tempfile.TemporaryDirectory(prefix="ego-board-bridge-") as td:
            binary=Path(td)/"probe"
            subprocess.run(["g++","-std=c++14","-O2","-I/usr/include/opencv4",
                str(Path(__file__).with_name("board_bridge_probe.cc")),"-lopencv_core","-lopencv_imgcodecs",
                "-lzmq","-pthread","-o",str(binary)],check=True)
            endpoint="ipc://"+str(Path(td)/"board.sock")
            process=subprocess.Popen([str(binary),endpoint],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            ctx=zmq.Context(); sock=None
            def connect():
                s=ctx.socket(zmq.REQ);s.linger=0;s.rcvtimeo=2000;s.sndtimeo=2000;s.connect(endpoint);return s
            def frame():
                sock.send(b"FRAME");parts=sock.recv_multipart();return json.loads(parts[0]),parts
            try:
                sock=connect()
                first,_=frame();self.assertEqual(first['kind'],'waiting')
                time.sleep(.2)
                h,parts=frame();self.assertEqual(h['kind'],'board_image')
                rgb=cv2.imdecode(np.frombuffer(parts[1],np.uint8),cv2.IMREAD_COLOR)
                self.assertEqual(rgb.shape,(1024,1280,3))
                np.testing.assert_allclose(rgb[500,500],[40,120,200],atol=3)
                stamp=h['device_time'];sock.close();sock=connect()
                time.sleep(.2);h,_=frame();self.assertGreater(h['device_time'],stamp)
                time.sleep(1.7) # requests stop: native acquisition stops copying/encoding
                h,_=frame();self.assertEqual(h['kind'],'waiting')
                time.sleep(.2);h,_=frame();self.assertEqual(h['kind'],'board_image')
            finally:
                if sock is not None:sock.close()
                ctx.term();process.terminate();process.communicate(timeout=3)

    def test_native_world_reference_and_live_image_before_tracking(self):
        repo=Path(__file__).resolve().parents[2]/"ORB_SLAM3-Cyperstereo"
        build=repo/"build"
        if not (build/"libORB_SLAM3.a").is_file():
            self.skipTest("Build cyperstereo_online first")
        link_file = build/"link-libraries.txt"
        if not link_file.is_file():
            link_file = build/"CMakeFiles/cyperstereo_online.dir/link.txt"
        link=shlex.split(link_file.read_text())
        libraries=link[link.index("libORB_SLAM3.a"):]
        with tempfile.TemporaryDirectory(prefix="ego-world-preview-") as td:
            # Match Eigen's vectorization/alignment ABI in the production library.
            command=["g++","-std=c++14","-O0","-march=native",str(Path(__file__).with_name("world_preview_probe.cc"))]
            for path in (repo,repo/"include",repo/"include/CameraModels",repo/"Thirdparty/Sophus",
                         Path("/usr/include/eigen3"),Path("/usr/include/opencv4")):
                command.append("-I"+str(path))
            command.extend(["-Wl,-rpath,/usr/local/lib:"+str(repo/"Thirdparty/DBoW2/lib")+":"+str(repo/"Thirdparty/g2o/lib"),
                            *libraries,"-o",td+"/probe"])
            subprocess.run(command,cwd=build,check=True,capture_output=True,text=True)
            subprocess.run([td+"/probe"],check=True,capture_output=True,text=True,timeout=10)
