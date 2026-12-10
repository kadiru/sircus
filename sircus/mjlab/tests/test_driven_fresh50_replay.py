"""Fresh-position replay routes remain read-only and isolated from older evidence."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from sircus.mjlab.interface import RequestError
from sircus.mjlab.interactive_driven_server import driven_handler, fresh50_recorded_replay, last_miss_recorded_replay, parser


class Fresh50ReplayTests(unittest.TestCase):
    def fixture(self, root):
        identifier='fresh-01';raw=b'{"recorded":true}\n'
        (root/(identifier+'.json')).write_bytes(raw)
        manifest={'version':'sircus-driven-fresh50-replay-manifest-v1','replays':{identifier:{'file':identifier+'.json','sha256':hashlib.sha256(raw).hexdigest()}}}
        (root/'manifest.json').write_text(json.dumps(manifest));return identifier,raw

    def test_exact_separate_manifest_and_refused_bad_ids(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);identifier,raw=self.fixture(root)
            self.assertEqual(fresh50_recorded_replay(root,identifier),raw)
            with self.assertRaises(RequestError):last_miss_recorded_replay(root,identifier)
            for invalid in ('../fresh-01','-bad','UPPER','a'*81,'fresh-02'):
                with self.assertRaises(RequestError):fresh50_recorded_replay(root,invalid)
            (root/(identifier+'.json')).write_bytes(b'changed')
            with self.assertRaises(RequestError):fresh50_recorded_replay(root,identifier)

    def test_http_route_returns_exact_bytes_without_planner(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);identifier,raw=self.fixture(root)
            handler=object.__new__(driven_handler(None,None,None,None,None,root));handler.path='/api/driven-fresh50-replays/'+identifier
            status=[];headers={};handler.wfile=io.BytesIO();handler.send_response=status.append;handler.send_header=lambda k,v:headers.update({k:v});handler.end_headers=lambda:None
            handler.do_GET();self.assertEqual(status,[200]);self.assertEqual(handler.wfile.getvalue(),raw);self.assertEqual(headers['Content-Length'],str(len(raw)))

    def test_optional_route_preserves_held_default_and_rejects_path_escape(self):
        with patch('sircus.mjlab.interactive_driven_server.revised_parser',return_value=argparse.ArgumentParser()):configured=parser()
        self.assertIsNone(configured.get_default('fresh50_replays'));self.assertEqual(configured.get_default('default_motion_mode'),'held')
        self.assertEqual(configured.parse_args(['--fresh50-replays','/tmp/fresh']).fresh50_replays,Path('/tmp/fresh'))
        with self.assertRaises(RequestError):fresh50_recorded_replay(None,'fresh-01')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'replays';root.mkdir();identifier,raw=self.fixture(root);outside=Path(d)/'outside.json';outside.write_bytes(raw)
            path=root/(identifier+'.json');path.unlink();path.symlink_to(outside)
            with self.assertRaises(RequestError):fresh50_recorded_replay(root,identifier)


if __name__=='__main__':unittest.main()
