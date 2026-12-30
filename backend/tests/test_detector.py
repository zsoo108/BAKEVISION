import unittest
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
from PIL import Image
from backend.services.detector import EXPECTED_NAMES
from backend.database.store import ROOT, DomainError
from backend.services.detector import Detector


class DetectorTests(unittest.TestCase):
    def test_inference_contract_and_image_validation(self):
        detector=Detector()
        products=[dict(id=c+1,class_id=c,name=str(c),price=1) for c in range(8)]
        sample = (ROOT/'test_bread.jpg').read_bytes()
        with Image.open(ROOT/'test_bread.jpg') as photo:
            plot = Mock(return_value=np.zeros((photo.height, photo.width, 3), dtype='uint8'))
        boxes = [SimpleNamespace(cls=[1], conf=[.9], xyxy=[np.array([1, 2, 20, 30])]),
                 SimpleNamespace(cls=[1], conf=[.8], xyxy=[np.array([21, 2, 40, 30])])]
        model = Mock()
        model.names = dict(enumerate(EXPECTED_NAMES))
        model.predict.return_value = [SimpleNamespace(plot=plot, boxes=boxes)]
        yolo = Mock(return_value=model)
        with patch.dict(sys.modules, {'ultralytics': SimpleNamespace(YOLO=yolo)}):
            result = detector.detect(sample, .25, products)
            detector.detect(sample, .25, products)
        yolo.assert_called_once()
        self.assertEqual(model.predict.call_count, 2)
        self.assertEqual(model.predict.call_args.kwargs['conf'], .25)
        self.assertEqual(model.predict.call_args.kwargs['imgsz'], 640)
        self.assertEqual(result['items'], [{'product_id': 2, 'quantity': 2}])
        self.assertTrue(result['image'].startswith('data:image/png;base64,'))
        self.assertTrue(result['detections'])
        for box in result['detections']:
            self.assertEqual(box['product_id'],box['class_id']+1)
            x1,y1,x2,y2=box['box']
            self.assertTrue(0<=x1<x2<=result['width'])
            self.assertTrue(0<=y1<y2<=result['height'])
        self.assertEqual(sum(x['quantity'] for x in result['items']),len(result['detections']))
        with self.assertRaises(DomainError) as ctx:detector.detect(b'bad image',.25,products)
        self.assertEqual(ctx.exception.code,'invalid_image')
        with detector.lock:
            with self.assertRaises(DomainError) as busy:
                detector.detect((ROOT/'test_bread.jpg').read_bytes(),.25,products)
        self.assertEqual(busy.exception.status,429)


if __name__=='__main__':unittest.main()
