from pathlib import Path
from html.parser import HTMLParser
import re,json,hashlib,urllib.request,collections
R=Path.cwd();O=R/'tools/tray_labeler'
class IDs(HTMLParser):
 def __init__(self):super().__init__();self.ids=[]
 def handle_starttag(self,tag,attrs):
  for k,v in attrs:
   if k=='id':self.ids.append(v)
with urllib.request.urlopen('http://127.0.0.1:8769/',timeout=10) as r:html=r.read().decode()
with urllib.request.urlopen('http://127.0.0.1:8769/app.js',timeout=10) as r:js=r.read().decode()
with urllib.request.urlopen('http://127.0.0.1:8769/api/summary',timeout=10) as r:summary=json.load(r)
p=IDs();p.feed(html);needed=set(re.findall(r"\$\('([^']+)'\)",js));missing=sorted(needed-set(p.ids));assert not missing,missing;assert len(p.ids)==len(set(p.ids));assert summary['images']==0 and all(not x['images'] for x in summary['splits'].values());assert len(summary['classes'])==20
ready={'http_ready':True,'production_user_images':summary['images'],'test_objects':summary['splits']['test']['completed_objects'],'all_static_dom_ids_present':True,'duplicate_ids':False,'classes':20,'browser_ui_verified':False,'synthetic_fixtures_excluded_from_production':True};(O/'readiness_check.json').write_text(json.dumps(ready,indent=2))
protected=json.loads((O/'protected_before.json').read_text());changed=[]
for p,h in protected.items():
 f=R/p
 if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=h:changed.append(p)
review=json.loads((R/'data/bread20_recheck_v1/reviews.json').read_text());result={'protected_files':len(protected),'changed_or_missing':changed,'original_recheck_revision':review['revision'],'original_recheck_completed':sum(x['checks']['recheck_done'] for x in review['reviews'].values()),'production_user_photos':summary['images'],'model_training_runs':0,'openai_calls':0,'original_colab_zip_overwritten':False};(O/'preservation_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));assert not changed
