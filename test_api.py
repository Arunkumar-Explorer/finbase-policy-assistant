"""Run with python -m unittest -v test_api."""
import unittest
from fastapi.testclient import TestClient
from app import app


class PolicyAPI(unittest.TestCase):
    client = TestClient(app)

    def test_index(self):
        self.assertEqual(self.client.get('/health').json()['documents'], 6)
        self.assertIn('FinBase',self.client.get('/').text)

    def test_original(self):
        self.assertTrue(self.client.get('/policy/sample_5.pdf').content.startswith(b'%PDF'))
        self.assertEqual(self.client.get('/policy/app.py').status_code,404)

    def test_empty(self):
        for q in ['','   ','x'*351]:
            self.assertEqual(self.client.post('/ask',json={'question':q}).status_code,422)

    def test_unsupported(self):
        response = self.client.post('/ask',json={'question':'Does FinBase offer a 30-year home loan?'})
        self.assertIsNone(response.json()['source'])

    def test_follow_up(self):
        data = dict(question='What about after 25 months?',
                    previous='What is the personal loan foreclosure charge at 18 months?')
        result = self.client.post('/ask',json=data).json()
        self.assertIn('1.5%',result['answer'])
        self.assertEqual(result['source']['page'],3)
        self.assertIn('6.2',result['source']['section'])

