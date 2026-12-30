import subprocess,sys,time
from pathlib import Path
R=Path.cwd();O=R/'tools/bread_recheck';children=[];logs=[]
try:
 for name,cmd in [('production',[sys.executable,str(O/'server.py'),'--port','8767']),('browser',[sys.executable,str(O/'server.py'),'--port','8768','--workspace',str(R/'data/bread20_recheck_v1/browser_test')]),('chrome',[r'C:\Program Files\Google\Chrome\Application\chrome.exe','--headless=new','--disable-gpu','--disable-background-networking','--disable-sync','--no-first-run','--no-default-browser-check','--remote-debugging-port=9334','--user-data-dir='+str(O/'chrome_test_profile'),'http://127.0.0.1:8768/'])]:
  f=(O/(name+'_process.log')).open('w',encoding='utf8');logs.append(f);p=subprocess.Popen(cmd,cwd=R,stdout=f,stderr=f,creationflags=subprocess.CREATE_NO_WINDOW);children.append(p);print(name,p.pid,flush=True)
 while True:
  for p in children:
   if p.poll() is not None:print('exited',p.pid,p.returncode,flush=True)
  time.sleep(10)
finally:
 for p in children:
  if p.poll() is None:p.terminate()
 for f in logs:f.close()
