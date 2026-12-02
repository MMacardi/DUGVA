import math
import unittest

import cv2
import numpy as np

from scripts.estimate_airlock_heading import heading_from_motion, fit_motion
from scripts.score_airlock_experiment import associate_point
from uav_monitoring.geolocation import FlatGroundGeolocator


class AirlockHeadingTests(unittest.TestCase):
    def test_reference_association_ignores_geographic_error_and_rejects_ambiguity(self):
        targets=[{'class':'car','bbox':{'x1':0,'y1':0,'x2':20,'y2':20},'latitude':30,'longitude':-97},
                 {'class':'car','bbox':{'x1':100,'y1':100,'x2':120,'y2':120},'latitude':0,'longitude':0}]
        self.assertEqual(associate_point(targets,[110,110]),1)
        self.assertIsNone(associate_point(targets,[50,50]))
        self.assertIsNone(associate_point(targets+[targets[1]],[110,110]))

    def test_camera_heading_from_independent_planar_world_projection(self):
        points=np.array([[0.,0.,0.],[10.,0.,0.],[0.,10.,0.]])
        centre=np.array([320.,180.])
        delta=np.array([4.,3.,0.])  # North, east, down.
        for source_yaw,destination_yaw in ((0,0),(0,90),(75,80),(170,180),(270,270)):
            def pixels(position,yaw):
                R=FlatGroundGeolocator._body_to_ned(0,0,yaw)
                local=(points-position)@R
                return np.column_stack((local[:,1]*6+centre[0],-local[:,0]*6+centre[1])).astype(np.float32)
            a=pixels(np.zeros(3),source_yaw); b=pixels(delta,destination_yaw)
            affine=cv2.getAffineTransform(a,b)
            actual=heading_from_motion(affine,delta[1],delta[0])
            difference=(actual-destination_yaw+180)%360-180
            self.assertAlmostEqual(difference,0,places=3)

    def test_background_motion_fit_recovers_rotation_and_translation(self):
        rng=np.random.default_rng(42)
        image=rng.integers(0,256,(360,640),dtype=np.uint8)
        matrix=cv2.getRotationMatrix2D((320,180),4,1)
        matrix[:,2]+=np.array([8,-5])
        warped=cv2.warpAffine(image,matrix,(640,360))
        orb=cv2.ORB_create(nfeatures=2000)
        def features(img):
            keypoints,descriptors=orb.detectAndCompute(img,None)
            return np.float32([p.pt for p in keypoints]),descriptors
        estimate,count=fit_motion(features(image),features(warped),cv2.BFMatcher(cv2.NORM_HAMMING))
        self.assertGreater(count,20)
        np.testing.assert_allclose(estimate[:,:2],matrix[:,:2],atol=.003)
        np.testing.assert_allclose(estimate@np.array([320,180,1]),matrix@np.array([320,180,1]),atol=.5)


if __name__=='__main__': unittest.main()
