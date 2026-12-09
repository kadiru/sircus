import base64
import json
from pathlib import Path
import tempfile
import unittest

from sircus.mjlab.revised_interactive_web import compose_web_update,MEDIA_IDS,FILES,SELECTION_HTML


def fixture(root):
    folders=[root/n for n in ['live','old','new']]
    for p in folders:p.mkdir()
    assets=''.join(f'<script id="{n}" type="application/json">{{}}</script>\n' for n in MEDIA_IDS)
    old='<main><section id="revisedRuleComparison">Historical result</section><div id="preview"></div>'+assets+'</main>'
    values={str(i):'data:video/mp4;base64,'+base64.b64encode(f'video-{i}'.encode()).decode() for i in range(17)}
    live=old.replace('>{}</script>','>'+json.dumps(values)+'</script>',1)
    new=old.replace('<section id="revisedRuleComparison">','<section id="revisedRuleInteractive">New acceptance</section>\n<section id="revisedRuleComparison">').replace('<div id="preview">','<div id="preview">'+SELECTION_HTML)
    marker='// Revised rule comparison: audited fresh positions; never a live control.'
    append='// Revised interactive planner: audited HTTP acceptance; never a live control.'
    for p,html in zip(folders,[live,old,new]):
        for name in FILES:
            data=html if name=='index.html' else marker+'\nconst historical=1;\n' if name=='interactive-physics.mjs' else 'old code'
            if p.name=='new' and name=='interactive-physics.mjs':data+='\n'+append+'\nconst acceptance=2;\n'
            if p.name=='new' and name=='app.js':data='new reviewed code'
            (p/name).write_text(data)
    return folders


class WebComposeTest(unittest.TestCase):
    def test_preserves_all17_films_and_never_writes(self):
        with tempfile.TemporaryDirectory() as temp:
            folders=fixture(Path(temp));before={(p.name,n):(p/n).read_bytes() for p in folders for n in FILES}
            files,proof=compose_web_update(*folders)
            self.assertEqual(proof['embedded_videos'],17);self.assertEqual(len(proof['video_sha256_counts']),17)
            self.assertIn(b'New acceptance',files['index.html']);self.assertIn(b'Historical result',files['index.html'])
            self.assertEqual(sum(proof['video_sha256_counts'].values()),17)
            self.assertEqual(before,{(p.name,n):(p/n).read_bytes() for p in folders for n in FILES})

    def test_refuses_concurrent_edits_or_historical_mutations(self):
        for kind in ['live-code','live-html','new-history','new-style','old-renderer','lost-video']:
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as temp:
                live,old,new=fixture(Path(temp))
                p=live/'app.js' if kind=='live-code' else live/'index.html' if kind in ['live-html','lost-video'] else new/'index.html' if kind=='new-history' else new/'style.css' if kind=='new-style' else new/'interactive-physics.mjs'
                s=p.read_text()
                s=s.replace('Historical result','Changed history') if kind in ['live-html','new-history'] else s.replace('data:video/mp4;base64,','data:audio/mp3;base64,',1) if kind=='lost-video' else s.replace('historical=1','historical=9') if kind=='old-renderer' else s+'changed'
                p.write_text(s)
                with self.assertRaises(ValueError):compose_web_update(live,old,new)

if __name__=='__main__':unittest.main()
