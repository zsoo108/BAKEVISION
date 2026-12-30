import subprocess
from pathlib import Path
O=Path('tools/bread_recheck').resolve();f=(O/'edge_local_test.log').open('w');p=subprocess.Popen([r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe','--headless=new','--no-sandbox','--disable-crash-reporter','--disable-breakpad','--disable-gpu','--disable-background-networking','--no-first-run','--remote-debugging-port=9334','--user-data-dir='+str(O/'edge_local_test_profile'),'http://127.0.0.1:8768/'],stdout=f,stderr=f,creationflags=subprocess.CREATE_NO_WINDOW);print('edge',p.pid,flush=True);print('exit',p.wait(),flush=True)
