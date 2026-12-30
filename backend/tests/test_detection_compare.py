import base64
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from PIL import Image
from fastapi.testclient import TestClient
from backend.main import create_app
from backend.database.store import DomainError
from backend.services.detection_compare import compare_image, provider_status
from backend.services.openai_vision import OpenAIVision, parse_detections
import httpx


class ComparisonTests(unittest.TestCase):
    def image(self, orientation=None):
        output=io.BytesIO()
        image=Image.new('RGB',(80,40),'white')
        exif=image.getexif()
        if orientation: exif[274]=orientation
        image.save(output,format='JPEG',exif=exif)
        return output.getvalue()

    def test_retired_service_never_sends_credentials_or_images(self):
        detector=Mock()
        detector.detect.return_value={'detections':[{'class_id':1,'name':'croissant','confidence':.8,'box':[1,2,30,40]}], 'warnings':[]}
        with patch('socket.socket.connect',side_effect=AssertionError('Network is forbidden')):
            result=compare_image(self.image(6),.25,detector,[])
        self.assertEqual((result['width'],result['height']),(40,80))
        canonical=base64.b64decode(result['image'].split(',')[1])
        self.assertEqual(canonical,detector.detect.call_args.args[0])
        self.assertEqual(Image.open(io.BytesIO(canonical)).size,(40,80))
        self.assertFalse(result['external']['request_sent'])
        self.assertIsNone(result['external']['detections'])
        self.assertIsNone(result['external']['elapsed_ms'])
        self.assertEqual(result['local']['detections'][0]['box'],[1,2,30,40])

    def test_yolo_failure_and_invalid_images_are_not_success(self):
        detector=Mock()
        detector.detect.side_effect=DomainError(503,'inference_unavailable','Model unavailable')
        result=compare_image(self.image(),.25,detector,[])
        self.assertEqual(result['local']['status'],'error')
        self.assertFalse(result['external']['request_sent'])
        with self.assertRaises(DomainError): compare_image(b'invalid',.25,detector,[])

    def test_external_consent_and_failure_do_not_destroy_local_results(self):
        detector=Mock()
        detector.detect.return_value={'detections':[], 'warnings':[]}
        external=Mock()
        compare_image(self.image(),.25,detector,[],False,external)
        external.analyze.assert_not_called()
        external.analyze.side_effect=DomainError(429,'external_quota_or_rate_limit','Rate limited')
        result=compare_image(self.image(),.25,detector,[],True,external)
        self.assertEqual(result['local']['status'],'success')
        self.assertEqual(result['external']['status'],'error')
        self.assertIsNone(result['external']['detections'])

    def test_openai_coordinate_conversion_and_invalid_output(self):
        import json
        data={'status':'completed','output':[{'content':[{'type':'output_text','text':json.dumps({'detections':[{'name':'bread','self_assessed_confidence':.7,'box':[100,200,900,800]}]})}]}]}
        self.assertEqual(parse_detections(data,200,100)[0]['box'],[20,20,180,80])
        data['output'][0]['content'][0]['text']='{"detections":[{"name":"bread","self_assessed_confidence":0.7,"box":[900,0,100,1000]}]}'
        with self.assertRaises(DomainError):parse_detections(data,200,100)

    def test_openai_auth_timeout_and_missing_key_are_sanitized(self):
        for failure,code in [(httpx.Response(401),'external_auth_failed'),(httpx.Response(429),'external_quota_or_rate_limit'),(httpx.ReadTimeout('hidden'),'external_timeout')]:
            with self.subTest(code=code), patch('backend.services.openai_vision.configuration',return_value=('test-secret-not-real','gpt-4.1-mini')), patch('backend.services.openai_vision.httpx.Client') as client:
                post=client.return_value.__enter__.return_value.post
                if isinstance(failure,Exception):post.side_effect=failure
                else:post.return_value=failure
                with self.assertRaises(DomainError) as caught:OpenAIVision().analyze(self.image(),80,40)
                self.assertEqual(caught.exception.code,code)
                self.assertNotIn('test-secret',caught.exception.message)
                self.assertEqual(post.call_count,1)
        with patch('backend.services.openai_vision.configuration',return_value=('','gpt-4.1-mini')), patch('backend.services.openai_vision.httpx.Client') as client:
            with self.assertRaises(DomainError):OpenAIVision().analyze(self.image(),80,40)
            client.assert_not_called()

    def test_api_does_not_create_orders_and_existing_yolo_remains_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            app=create_app(Path(tmp)/'test.sqlite3')
            app.state.detector.detect=Mock(return_value={'detections':[], 'warnings':[], 'items':[]})
            with TestClient(app) as client:
                self.assertEqual(client.get('/api/dev/detection-comparison/status').json(),provider_status())
                response=client.post('/api/dev/detection-comparison',files={'file':('sample.jpg',self.image(),'image/jpeg')})
                self.assertEqual(response.status_code,200)
                self.assertFalse(response.json()['external']['request_sent'])
                self.assertEqual(client.get('/api/orders').json()['total'],0)
                self.assertEqual(client.post('/api/detect',files={'file':('sample.jpg',self.image(),'image/jpeg')}).status_code,200)
                self.assertEqual(client.post('/api/dev/detection-comparison',files={'file':('bad.jpg',b'bad','image/jpeg')}).status_code,422)
                self.assertEqual(client.post('/api/dev/detection-comparison',data={'confidence':2},files={'file':('sample.jpg',self.image(),'image/jpeg')}).status_code,422)
                self.assertEqual(client.post('/api/dev/detection-comparison',files={'file':('huge.jpg',b'x'*(10*1024*1024+1),'image/jpeg')}).status_code,413)


if __name__=='__main__': unittest.main()
