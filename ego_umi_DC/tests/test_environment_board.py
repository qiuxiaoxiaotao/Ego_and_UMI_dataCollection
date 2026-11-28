"""Fixed board geometry and multi-device alignment, without cameras or Viewer."""
from dataclasses import replace
from pathlib import Path
import math
import json
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import rerun as rr

from ego_umi_DC.config import load_config
from ego_umi_DC.environment_board import (BoardSpec, BoardDetector, BoardResult, Observation,
    BoardWorker, AlignmentWindow, inverse, upright_world, pose_matrix, make_board_detectors)
from ego_umi_DC.aprilgrid import FisheyeCamera
from ego_umi_DC.geometry import matrix_quaternion, quaternion_matrix
from ego_umi_DC.board_visualizer import BoardVisualizer
from ego_umi_DC.recording.controller import anchor_snapshot
from ego_umi_DC.transport import Packet
from ego_umi_DC.tests.test_core import Capture
from ego_umi_DC.visualizer import placeholder
from ego_umi_DC.anchoring import PoseSample, sample_at


def transform(rv=(0.,0.,0.), t=(0.,0.,0.)):
    T=np.eye(4); T[:3,:3]=cv2.Rodrigues(np.asarray(rv,float))[0]; T[:3,3]=t
    return T


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.config=load_config()
        self.spec=BoardSpec(self.config.aprilgrid.target)
        self.cam=FisheyeCamera(np.array([[415.,0,640],[0,416.,512],[0,0,1.]]),
                              np.array([.014,.009,-.004,-.0002]),(1280,1024),np.eye(3),np.zeros(3))
        self.detector=BoardDetector(self.spec,self.cam,self.config.aprilgrid)

    def projected(self,T,ids,noise=0):
        rng=np.random.default_rng(43)
        return [cv2.fisheye.projectPoints(self.spec.corners[i].reshape(-1,1,3),
                cv2.Rodrigues(T[:3,:3])[0],T[:3,3],self.cam.K,self.cam.D)[0]
                +rng.normal(0,noise,(4,1,2)) for i in ids]

    def test_pdf_layout_corner_orientation_and_scale(self):
        np.testing.assert_allclose(self.spec.size,[.4125,.4125])
        np.testing.assert_allclose(self.spec.corners[0],
            [[-.15125,-.20625,0],[-.20625,-.20625,0],[-.20625,-.15125,0],[-.15125,-.15125,0]])
        # Independent construction of the source PDF layout, including 180-degree
        # printed rotation; decoder must identify all IDs and the correct corners.
        gray=np.full((900,900),255,np.uint8)
        dic=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        for row in range(6):
            for col in range(6):
                x,y=60+col*130,60+(5-row)*130
                gray[y:y+100,x:x+100]=cv2.aruco.generateImageMarker(dic,6*row+col,100,borderBits=2)[::-1,::-1]
        corners,ids,_=self.detector.detector.detectMarkers(gray)
        self.assertEqual(set(ids.ravel()),set(range(36)))
        for cs,i in zip(corners,ids.ravel()):
            row,col=divmod(int(i),6); x,y=60+col*130,60+(5-row)*130
            np.testing.assert_allclose(cs.reshape(4,2),[[x+99,y+99],[x,y+99],[x,y],[x+99,y]],atol=1)

    def test_full_and_different_partial_views_give_same_metric_pose(self):
        T=transform((3.,.1,.15),(.02,.06,.65))
        for ids in (list(range(36)),[0,1,2,6,7,8],[21,22,23,27,28,29,33,34,35]):
            with self.subTest(ids=ids):
                obs=self.detector.solve(self.projected(T,ids),ids,*self.cam.size)
                self.assertIsNotNone(obs)
                np.testing.assert_allclose(obs.board_from_camera,inverse(T),atol=1e-6)

    def test_front_parallel_and_noisy_pose(self):
        for rv,noise in (((math.pi,0,0),0),((2.8,.1,.12),.15)):
            T=transform(rv,(0,0,.6));ids=list(range(36))
            obs=self.detector.solve(self.projected(T,ids,noise),ids,*self.cam.size)
            self.assertIsNotNone(obs)
            np.testing.assert_allclose(obs.board_from_camera,inverse(T),atol=.015)

    def test_source_pdf_at_fisheye_edge_keeps_good_corners(self):
        # Rasterize the actual source, then pass a rendered fisheye JPEG through
        # the complete decoder. The former normalized 2/f threshold discarded
        # almost all these tags even though their sensor-pixel residuals are low.
        source=Path(self.config.aprilgrid.target).parent/self.spec.metadata['sourcePdf']
        poppler='/usr/bin/pdftoppm' if Path('/usr/bin/pdftoppm').is_file() else shutil.which('pdftoppm')
        if not source.is_file() or not poppler:
            self.skipTest('Requires source PDF and Poppler for this regression')
        _,detectors=make_board_detectors(self.config)
        detector=detectors[self.config.devices[1].serial]
        cam=detector.camera
        with tempfile.TemporaryDirectory() as folder:
            prefix=Path(folder)/'board'
            subprocess.run([poppler,'-singlefile','-scale-to','2600','-gray','-png',str(source),str(prefix)],
                           check=True,capture_output=True)
            page=cv2.imread(str(prefix)+'.png',cv2.IMREAD_GRAYSCALE)
        x,y=np.meshgrid(np.arange(1280),np.arange(1024))
        px=np.stack((x,y),-1).astype(float)
        rays2=cv2.fisheye.undistortPoints(px.reshape(-1,1,2),cam.K,cam.D).reshape(1024,1280,2)
        rays=np.dstack((rays2,np.ones((1024,1280))))
        T=transform((3.,.3,.2),(.3,.1,.5)); R,t=T[:3,:3],T[:3,3]
        depth=(R[:,2]@t)/(rays@R[:,2])
        board=(rays*depth[:,:,None]-t)@R
        image=cv2.remap(page,((board[:,:,0]+.25)*page.shape[1]/.5).astype(np.float32),
            ((.25-board[:,:,1])*page.shape[0]/.5).astype(np.float32),cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,borderValue=210)
        image[depth<=0]=210
        jpeg=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,95])[1].tobytes()
        obs=detector.detect(jpeg)
        self.assertIsNotNone(obs,detector.diagnostics)
        self.assertGreaterEqual(len(obs.ids),6)
        self.assertLess(obs.error,2.)
        np.testing.assert_allclose(obs.board_from_camera,inverse(T),atol=.035)

    def test_failure_reports_actual_stage_and_saves_bounded_numeric_evidence(self):
        T=transform((3.,.1,.15),(.02,.06,.65))
        ids=list(range(6))
        self.assertIsNone(self.detector.solve(self.projected(T,ids),ids,*self.cam.size))
        self.assertEqual(self.detector.diagnostics['stage'],'BOARD_INLIERS')
        self.assertEqual(self.detector.diagnostics['rows'],1)
        with tempfile.TemporaryDirectory() as folder, patch.object(BoardWorker,'_run'):
            worker=BoardWorker('ipc:///unused',self.detector,5,diagnostics_path=folder)
            try:
                worker._save_diagnostic(123.,0,False)
                path=Path(folder)/'latest_rejected.json'
                saved=json.loads(path.read_text())
                self.assertEqual(saved['detection']['ids'],ids)
                self.assertEqual(saved['detection']['stage'],'BOARD_INLIERS')
                self.assertEqual(saved['device_time'],123.)
                self.assertEqual(saved['camera']['K'],self.cam.K.tolist())
                worker._save_diagnostic(124.,0,False)
                self.assertEqual(json.loads(path.read_text())['device_time'],123.)
                self.assertEqual([p.name for p in Path(folder).iterdir()],['latest_rejected.json'])
            finally: worker.close()

    def test_duplicate_ids_small_strip_and_wrong_grid_are_rejected(self):
        T=transform((3.,.1,.15),(.02,.06,.65));ids=list(range(36))
        points=self.projected(T,ids)
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            self.detector.solve(points+[points[0]],ids+[0],*self.cam.size)
        self.assertIsNone(self.detector.solve(points[:6],ids[:6],*self.cam.size))
        self.assertIsNone(self.detector.solve(points[:3],ids[:3],*self.cam.size))
        wrong=np.random.default_rng(8).permutation(ids)
        self.assertIsNone(self.detector.solve(points,wrong,*self.cam.size))

    def test_outlier_tag_is_removed_and_unstable_transform_cannot_lock(self):
        T=transform((3.,.1,.15),(.02,.06,.65));ids=list(range(36));points=self.projected(T,ids)
        points[7]=points[7]+np.array([60,80])
        obs=self.detector.solve(points,ids,*self.cam.size)
        self.assertIsNotNone(obs);self.assertNotIn(7,obs.ids)
        w=AlignmentWindow(self.config.aprilgrid)
        for i in range(20):
            bad=np.eye(4);bad[0,3]=.1*(i%2)
            self.assertIsNone(w.add(i*.2,bad,obs))

    def test_upright_rotation_and_quaternion_roundtrip(self):
        for rv in ((3.,.1,.15),(0,0,math.pi),(.2,.8,-.2)):
            T=transform(rv); R=T[:3,:3]
            np.testing.assert_allclose(quaternion_matrix(matrix_quaternion(R)),R,atol=1e-12)
            W=upright_world(T)
            np.testing.assert_allclose(W[:3,:3]@R@np.array([0,0,1]),[0,0,1],atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(W[:3,:3]),1.)


class FakeWorker:
    def __init__(self): self.results=[];self.enabled=True;self.generation=0
    def drain(self): result,self.results=self.results,[];return result
    def enable(self,value,generation): self.enabled=value;self.generation=generation
    def close(self): pass


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        base=load_config()
        self.config=replace(base,devices=tuple(replace(d,pose_convention='T_wc') for d in base.devices))
        self.workers={d.serial:FakeWorker() for d in self.config.devices}
        self.output=Capture();self.view=BoardVisualizer(self.config,self.output,self.workers)
        self.jpeg=placeholder('OFFLINE TEST')
        self.epochs={d.serial:100+i for i,d in enumerate(self.config.devices)}
        self.transforms={d.serial:transform((.1*i,.15*i,.4*i),(i,2*i,0)) for i,d in enumerate(self.config.devices)}
        self.feed(0.)

    def tearDown(self): self.view.close()

    def feed(self,t,only=None):
        for i,d in enumerate(self.config.devices):
            if only and d.serial!=only:continue
            sn=d.serial;T=transform((0,0,t*.1),(10+i+t,20+i,30))
            self.view.process(Packet(sn,'image',100*(i+1)+t,t,(self.jpeg,self.jpeg)))
            self.view.process(Packet(sn,'pose',100*(i+1)+t,t,(T[:3,3],matrix_quaternion(T[:3,:3])),self.epochs[sn]))

    def detect(self,t,devices=None,tick=None):
        for i,d in enumerate(self.config.devices):
            if devices and d.serial not in devices:continue
            sn=d.serial;sample=self.view.states[sn].history[-1]
            T=self.transforms[sn]@pose_matrix(sample)
            obs=Observation(T,tuple(range(6)),.2)
            self.workers[sn].results.append(BoardResult(self.view.generations[sn],100*(i+1)+t,obs))
        self.view.tick(t if tick is None else tick)

    def lock(self,devices=None):
        for i in range(1,9):
            self.feed(i*.2);self.detect(i*.2,devices)

    def test_all_hidden_before_lock_images_visible(self):
        self.assertEqual(self.view.metrics['image_pairs_displayed'],3)
        self.assertTrue(all(s.last_position is None for s in self.view.states.values()))
        self.assertFalse(any('/pose' in path for _,path,_ in self.output.events))
        with self.assertRaisesRegex(ValueError,'环境大标定板'):
            anchor_snapshot(self.view,self.config.devices,0.)

    def test_independent_locks_true_orientation_midpoint_and_newest_only(self):
        sn=self.config.devices[1].serial
        for i in range(1,8):
            self.feed(i*.2);self.detect(i*.2,[sn])
        self.feed(1.6)
        # Detection carries the older optical pose while VIO continues moving.
        sample=self.view.states[sn].history[-1]
        obs=Observation(self.transforms[sn]@pose_matrix(sample),tuple(range(6)),.2)
        self.workers[sn].results.append(BoardResult(0,201.6,obs))
        self.feed(1.8);self.view.tick(1.81)
        s=self.view.states[sn]
        self.assertIsNotNone(s.relative);self.assertFalse(self.workers[sn].enabled)
        self.assertIsNone(self.view.head.relative)
        self.assertEqual(len(s.trajectory.points),1)
        latest=s.history[-1]
        expected=self.view.world_from_board@self.transforms[sn]@pose_matrix(latest)
        np.testing.assert_allclose(s.last_position,expected[:3,3]+expected[:3,:3]@s.midpoint_offset,atol=1e-9)
        np.testing.assert_allclose(s.relative.matrix,self.view.world_from_board[:3,:3]@self.transforms[sn][:3,:3],atol=1e-9)
        times=[t for t,p,_ in self.output.events if p==f'world/devices/{sn}/pose']
        self.assertEqual(times,[1.81])
        # Only-hand recording still requires/retains the shared board transform.
        snapshot=anchor_snapshot(self.view,[s.device],1.81)
        self.assertEqual(snapshot['left_hand']['epoch_semantics'],'vio_map_lifetime')
        self.assertEqual(snapshot['left_hand']['vio_output_frame'],'stable_vio_world_v1')
        self.feed(2.0);self.assertEqual(len(s.trajectory.points),2)

    def test_loss_and_head_stop_keep_hands_world_reset_affects_one(self):
        self.lock(); states=list(self.view.states.values());before=[s.relative for s in states]
        self.view.tick(3.3)
        self.assertTrue(all(s.pose_stale for s in states))
        self.assertTrue(all(s.last_position is not None for s in states))
        self.feed(3.4)
        self.assertTrue(all(s.relative is b for s,b in zip(states,before)))
        self.assertEqual(len(states[1].trajectory.points),1)
        self.view.stop_device(3.5,states[0].device.serial)
        self.assertIs(states[1].relative,before[1])
        self.epochs[states[1].device.serial]+=1
        self.feed(3.6)
        self.assertIsNone(states[1].relative);self.assertTrue(states[1].model_visible)
        self.assertTrue(states[1].pose_stale);self.assertIsNotNone(states[1].last_position)
        self.assertIs(states[2].relative,before[2]);self.assertTrue(self.workers[states[1].device.serial].enabled)
        self.assertFalse(any(p==f'world/devices/{states[1].device.serial}/trajectory' for _,p,_ in self.output.events))

    def test_locked_devices_do_not_need_board_again_after_normal_motion_or_gap(self):
        self.lock()
        states=list(self.view.states.values())
        anchors=[s.relative for s in states]
        generations=dict(self.view.generations)
        starts=[e for e in self.output.events if e[1].endswith('/start')]
        # No more detections; include a multi-second tracking gap and recovery.
        for t in (1.8,2.,2.2,4.,4.2,4.4):
            self.view.tick(t)
            self.feed(t+.01)
        self.assertTrue(all(s.relative is a for s,a in zip(states,anchors)))
        self.assertEqual(self.view.generations,generations)
        self.assertTrue(all(not w.enabled for w in self.workers.values()))
        self.assertTrue(all(not s.pose_stale and s.last_position is not None for s in states))
        self.assertEqual(len([e for e in self.output.events if e[1].endswith('/start')]),len(starts))

    def test_rebuilt_map_retains_model_and_history_until_fresh_relock(self):
        self.lock()
        state=list(self.view.states.values())[1];sn=state.device.serial
        old_position=state.last_position.copy();previous=len(self.output.events)
        path_index=state.trajectory.index;self.epochs[sn]+=1
        self.feed(1.8);self.view.tick(1.8)
        np.testing.assert_allclose(state.last_position,old_position)
        self.assertTrue(state.model_visible and state.pose_stale and state.started)
        self.assertIsNone(state.relative)
        self.assertTrue(self.workers[sn].enabled)
        self.assertGreater(state.trajectory.index,path_index)
        with self.assertRaisesRegex(ValueError,'环境大标定板'):
            anchor_snapshot(self.view,[state.device],1.8)
        # An old generation must not accidentally resurrect the alignment.
        self.workers[sn].results.append(BoardResult(0,201.8,Observation(np.eye(4),tuple(range(6)),.1)))
        self.view.tick(1.81);self.assertIsNone(state.relative)
        for i in range(8):
            t=2.+i*.2;self.feed(t);self.detect(t,[sn])
        self.assertIsNotNone(state.relative)
        self.assertFalse(state.pose_stale or self.workers[sn].enabled)
        self.assertEqual(len(state.trajectory.points),1)  # no pre-lock backlog
        for _,path,values in self.output.events[previous:]:
            if path in (f'world/devices/{sn}/pose',f'world/devices/{sn}/start',f'world/devices/{sn}/trajectory'):
                self.assertFalse(any(isinstance(v,rr.Clear) for v in values))
        self.assertFalse(any(p==f'world/devices/{sn}/start' for _,p,_ in self.output.events[previous:]))

    def test_matching_pose_must_arrive_before_using_detection(self):
        sn=self.config.devices[0].serial
        self.workers[sn].results.append(BoardResult(0,100.05,Observation(np.eye(4),tuple(range(6)),.2)))
        self.view.tick(.06)
        self.assertEqual(len(self.view.windows[sn].samples),0)
        self.assertEqual(len(self.view.pending_boards[sn]),1)

    def test_board_pose_matching_never_extrapolates(self):
        h=[PoseSample(1.,np.zeros(3),np.array([0,0,0,1.])),
           PoseSample(1.1,np.ones(3),np.array([0,0,0,1.]))]
        self.assertIsNone(sample_at(h,.99,.067,allow_nearest=False))
        self.assertIsNone(sample_at(h,1.11,.067,allow_nearest=False))
        self.assertIsNotNone(sample_at(h,1.+4e-7,.067,allow_nearest=False))
        np.testing.assert_allclose(sample_at(h,1.05,.067,allow_nearest=False).position,[.5,.5,.5])


if __name__=='__main__': unittest.main()
