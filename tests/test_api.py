import base64
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from app.main import app


class FakeDetector:
    def run(self, frame, confidence):
        return frame, [{"class_id": 0, "label": "person", "confidence": 0.9, "box_xyxy": [0, 0, 2, 2]}]


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        _, encoded = cv2.imencode('.jpg', np.zeros((8, 12, 3), dtype=np.uint8))
        self.image = encoded.tobytes()

    def test_detection_response(self):
        with patch('app.main.get_detector', return_value=FakeDetector()):
            response = self.client.post('/api/detect?confidence=0.3', files={'file': ('sample.jpg', self.image, 'image/jpeg')})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual((body['image_width'], body['image_height'], body['count']), (12, 8, 1))
        self.assertEqual(body['detections'][0]['label'], 'person')
        self.assertTrue(base64.b64decode(body['annotated_image'].split(',', 1)[1]))

    def test_invalid_image(self):
        response = self.client.post('/api/detect', files={'file': ('bad.jpg', b'not an image', 'image/jpeg')})
        self.assertEqual(response.status_code, 400)

    def test_confidence_validation(self):
        response = self.client.post('/api/detect?confidence=1', files={'file': ('a.jpg', self.image, 'image/jpeg')})
        self.assertEqual(response.status_code, 422)

    def test_large_upload_rejected(self):
        response = self.client.post('/api/detect', files={'file': ('large.jpg', b'x' * (10 * 1024 * 1024 + 1), 'image/jpeg')})
        self.assertEqual(response.status_code, 413)


if __name__ == '__main__':
    unittest.main()
