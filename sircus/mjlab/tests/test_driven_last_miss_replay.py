"""Read-only last-target replay routing; no sockets, planner or GPU."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from sircus.mjlab.interface import RequestError
from sircus.mjlab.interactive_driven_server import driven_handler, last_miss_recorded_replay, recovery_recorded_replay, parser


class LastMissReplayTests(unittest.TestCase):
    def fixture(self, root):
        identifier='confirm-10-r1'
        raw=b'{"measured":true}\n'
        (root/(identifier+'.json')).write_bytes(raw)
        manifest={'version':'sircus-driven-last-miss-replay-manifest-v1','replays':{
            identifier:{'file':identifier+'.json','sha256':hashlib.sha256(raw).hexdigest()}}}
        (root/'manifest.json').write_text(json.dumps(manifest))
        return identifier,raw,manifest

    def test_separate_exact_manifest_and_safe_ids(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);identifier,raw,manifest=self.fixture(root)
            self.assertEqual(last_miss_recorded_replay(root,identifier),raw)
            for invalid in ('../'+identifier,'-bad','UPPER','a'*81,identifier+'.json'):
                with self.assertRaises(RequestError):last_miss_recorded_replay(root,invalid)
            with self.assertRaises(RequestError):recovery_recorded_replay(root,identifier)
            (root/(identifier+'.json')).write_bytes(b'changed')
            with self.assertRaises(RequestError):last_miss_recorded_replay(root,identifier)

    def test_http_route_returns_same_bytes_without_instantiating_planner(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);identifier,raw,_=self.fixture(root)
            handler=object.__new__(driven_handler(None,None,None,None,root))
            handler.path='/api/driven-last-miss-replays/'+identifier
            status=[];headers={};handler.wfile=io.BytesIO()
            handler.send_response=status.append;handler.send_header=lambda k,v:headers.update({k:v});handler.end_headers=lambda:None
            handler.do_GET()
            self.assertEqual(status,[200]);self.assertEqual(handler.wfile.getvalue(),raw)
            self.assertEqual(headers['Content-Length'],str(len(raw)))
            self.assertEqual(headers['X-Content-Type-Options'],'nosniff')

    def test_optional_namespace_and_symlink_escape_are_refused(self):
        with patch('sircus.mjlab.interactive_driven_server.revised_parser',return_value=argparse.ArgumentParser()):
            configured=parser()
        self.assertIsNone(configured.get_default('last_miss_replays'))
        self.assertEqual(configured.get_default('default_motion_mode'),'held')
        self.assertEqual(configured.parse_args(['--last-miss-replays','/tmp/replays']).last_miss_replays,Path('/tmp/replays'))
        with self.assertRaises(RequestError):last_miss_recorded_replay(None,'confirm-10-r1')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'recordings';root.mkdir();identifier,raw,_=self.fixture(root)
            outside=Path(d)/'outside.json';outside.write_bytes(raw)
            local=root/(identifier+'.json');local.unlink();local.symlink_to(outside)
            with self.assertRaises(RequestError):last_miss_recorded_replay(root,identifier)


if __name__=='__main__':unittest.main()
