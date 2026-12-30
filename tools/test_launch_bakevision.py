import argparse
import json
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
import launch_bakevision as launch


class LauncherTests(unittest.TestCase):
    def server(self, documents):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                value=documents.get(self.path)
                if value is None:
                    self.send_response(404);self.end_headers();return
                self.send_response(200);self.end_headers()
                self.wfile.write(value.encode() if isinstance(value,str) else json.dumps(value).encode())
            def log_message(self,*args): pass
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        return server.server_port

    def test_service_signatures_and_api_proxy_are_checked(self):
        documents={'/api/health':{'status':'ok','model_available':True},
                   '/api/products':{'products':[]},
                   '/openapi.json':{'info':{'title':'AI Bakery POS'},'paths':{k:{} for k in launch.REQUIRED_ROUTES}},
                   '/':'BAKEVISION /@vite/client', '/src/App.jsx':'POSWorkspace DetectionCompare'}
        port=self.server(documents)
        documents['/__bakevision_launcher.json']={'application':'BAKEVISION Vite','project':launch.PROJECT_ID,'api_target':f'http://127.0.0.1:{port}'}
        self.assertTrue(launch.backend_ready(port));self.assertTrue(launch.frontend_ready(port))
        self.assertTrue(launch.proxy_ready(port,port))
        route = '/api/analytics/sales-history'
        registered = documents['/openapi.json']['paths'].pop(route)
        self.assertFalse(launch.backend_ready(port))
        documents['/openapi.json']['paths'][route] = registered
        documents['/__bakevision_launcher.json']['api_target']='http://127.0.0.1:1'
        self.assertFalse(launch.proxy_ready(port,port))
        unrelated=self.server({'/api/health':{'status':'ok'},'/':'Other service'})
        self.assertFalse(launch.backend_ready(unrelated));self.assertFalse(launch.frontend_ready(unrelated))

    def test_foreign_port_is_rejected_without_starting_or_killing_any_process(self):
        port=self.server({'/api/health':{'service':'other'}})
        actual_wait=launch.wait_ready
        def fast_wait(probe,port,**kwargs):return actual_wait(probe,port,timeout=.01)
        args=argparse.Namespace(backend_port=port,frontend_port=5174,headless=True,no_browser=True)
        with patch.object(launch,'wait_ready',side_effect=fast_wait),patch.object(launch.subprocess,'Popen') as popen:
            with self.assertRaisesRegex(RuntimeError,'다른 프로그램'):
                launch.launch(args)
            popen.assert_not_called()

    def test_mutex_blocks_double_start_then_releases(self):
        with launch.startup_lock():
            with self.assertRaisesRegex(RuntimeError,'준비 중'):
                with launch.startup_lock():pass
        with launch.startup_lock():pass

    def test_failed_child_reports_immediately_instead_of_fixed_delay(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'backend.json'
            path.write_text(json.dumps({'role':'backend','status':'failed'}))
            with self.assertRaisesRegex(RuntimeError,'종료'):
                launch.wait_ready(lambda port:False,8000,status_file=path,timeout=1)


if __name__=='__main__':unittest.main()
